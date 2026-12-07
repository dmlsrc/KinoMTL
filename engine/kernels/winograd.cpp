#include "engine/kernels/winograd.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/winograd.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace vd = winograd;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::FunctionConstant;
using runtime::Size3;
using runtime::TensorView;

constexpr std::int64_t kWinogradTile = 6;  // output pixels per tile side, F(6x6, 3x3)
constexpr std::int64_t kPlanes = 64;       // 8x8 transform planes
constexpr std::uint32_t kMaxThreadsX = 256;
constexpr std::int64_t kU32 = std::numeric_limits<std::uint32_t>::max();
constexpr std::int64_t kI32 = std::numeric_limits<std::int32_t>::max();

constexpr Require require("winograd: ");

std::int64_t tiles(std::int64_t extent) {
    require(extent >= 0, "a tile extent cannot be negative");
    return extent / kWinogradTile + (extent % kWinogradTile != 0);
}

}  // namespace

VolumeShape VolumeShape::of(const TensorView& view) {
    return {view.dim(0), view.dim(1), view.dim(2), view.dim(3)};
}

bool is_f16_dense(const TensorView& view, int rank) {
    return view.dtype == DType::f16 && view.rank == rank && view.is_dense() && view.address != 0 &&
           view.address % 2 == 0;
}

bool is_activation(const TensorView& view, int rank) {
    return (view.dtype == DType::f16 || view.dtype == DType::f32) && view.rank == rank &&
           view.is_dense() && view.address != 0 &&
           view.address % runtime::dtype_size(view.dtype) == 0;
}

std::int64_t VolumeShape::pixels() const {
    return checked_product({frames, height, width}, "winograd volume pixels");
}

std::int64_t VolumeShape::elements() const {
    return checked_product({frames, height, width, channels}, "winograd volume elements");
}

std::string VolumeShape::describe() const {
    return "[" + std::to_string(frames) + ", " + std::to_string(height) + ", " +
           std::to_string(width) + ", " + std::to_string(channels) + "]";
}

WinogradKernels::WinogradKernels(runtime::Gpu& gpu, bool convolutions) : values(gpu) {
    if (!convolutions) {
        return;
    }
    const runtime::Library& library = gpu.library("winograd");
    const FunctionConstant plain_output[] = {{vd::kResidualConstant, 0}};
    const FunctionConstant residual_output[] = {{vd::kResidualConstant, 1}};
    const FunctionConstant three_taps[] = {{vd::kTapsConstant, 3}};
    const FunctionConstant one_tap[] = {{vd::kTapsConstant, 1}};
    // Built at once: cold, the tap sums take 0.2 to 0.6 s each.
    const runtime::PipelineRequest requests[] = {
        {&pixel_norm_silu, "pixel_norm_silu"},
        {&pixel_norm_silu_f32, "pixel_norm_silu_f32"},
        {&filter_bf16, "winograd_filter_transform_bf16"},
        {&filter_f16, "winograd_filter_transform_f16"},
        {&filter_f32, "winograd_filter_transform_f32"},
        {&input_f16, "winograd_input_transform_f16"},
        {&input_f32, "winograd_input_transform_f32"},
        {&tap_sum, "winograd_tap_sum_f16", three_taps},
        {&tap_sum_f32, "winograd_tap_sum_f32", three_taps},
        {&tap_sum_single, "winograd_tap_sum_f16", one_tap},
        {&tap_sum_single_f32, "winograd_tap_sum_f32", one_tap},
        {&output_plain, "winograd_output_transform", plain_output},
        {&output_residual, "winograd_output_transform", residual_output},
        {&output_plain_f32, "winograd_output_transform_f32", plain_output},
        {&output_residual_f32, "winograd_output_transform_f32", residual_output},
    };
    library.build(requests);
}

void encode_pixel_norm_silu_rows(const WinogradKernels& kernels, CommandBuffer& commands,
                                 const TensorView& input, std::int64_t first_row, std::int64_t rows,
                                 const TensorView& output, float eps) {
    require(is_activation(input, 4) && input.numel() > 0,
            "the PixelNorm input must be dense F16 or F32 [F, H, W, C], not " + input.describe());
    const VolumeShape shape = VolumeShape::of(input);
    require(
        first_row >= 0 && rows > 0 && first_row <= shape.height && rows <= shape.height - first_row,
        "PixelNorm's " + std::to_string(rows) + " rows from " + std::to_string(first_row) +
            " exceed height " + std::to_string(shape.height));
    const VolumeShape band{shape.frames, rows, shape.width, shape.channels};
    require(is_f16_dense(output, 4) && VolumeShape::of(output) == band &&
                output.address != input.address,
            "the PixelNorm rows must go to dense F16 " + band.describe() +
                " apart from their input, not " + output.describe());
    require(shape.channels % 4 == 0,
            "PixelNorm needs a multiple of 4 channels, not " + std::to_string(shape.channels));
    require(input.address % (input.dtype == DType::f32 ? 16 : 8) == 0 && output.address % 8 == 0,
            "PixelNorm rows need four-element vector alignment");
    // The kernel indexes within a run of rows in 32 bits.
    require(checked_product({rows, shape.width, shape.channels}, "PixelNorm row elements") <= kU32,
            "PixelNorm rows of " + band.describe() + " exceed the kernel's 32-bit offsets");
    const vd::PixelNormSiluParams params{
        u32(shape.channels, "channels"), eps,
        u32(checked_product({rows, shape.width}, "band pixels"), "band pixels"),
        u32(checked_product({shape.height, shape.width}, "frame pixels"), "frame pixels"),
        u32(checked_product({first_row, shape.width}, "first pixel"), "first pixel")};
    constexpr std::uint32_t kSimdgroups = 8;
    commands.barrier();
    commands.bind(vd::kPixelNormSiluInput, input.address);
    commands.bind(vd::kPixelNormSiluOutput, output.address);
    commands.bind_constant(vd::kPixelNormSiluParams, params);
    commands.dispatch(
        input.dtype == DType::f32 ? kernels.pixel_norm_silu_f32 : kernels.pixel_norm_silu,
        {groups(params.band_pixels, kSimdgroups), u32(shape.frames, "frames"), 1},
        {32 * kSimdgroups, 1, 1});
}

ChannelPlacement ChannelPlacement::depth_to_space(int t, int h, int w, int drop_rows) {
    require(t >= 1 && h >= 1 && w >= 1, "depth-to-space strides must be positive");
    require(drop_rows >= 0 && drop_rows < h,
            "a depth-to-space placement drops fewer rows than "
            "its row stride");
    return {Kind::depth_to_space, t, h, w, drop_rows};
}

ChannelPlacement ChannelPlacement::unpatchify(int patch) {
    require(patch >= 1, "the patch size must be positive");
    return {Kind::unpatchify, 1, patch, patch, 0};
}

ChannelPlacement ChannelPlacement::space_to_depth(int t, int h, int w) {
    require(t >= 1 && h >= 1 && w >= 1, "space-to-depth strides must be positive");
    return {Kind::space_to_depth, t, h, w, 0};
}

ChannelPlacement ChannelPlacement::subsample(int h, int w, int row, int column) {
    require(h >= 1 && w >= 1 && row >= 0 && row < h && column >= 0 && column < w,
            "a subsample keeps a phase below each positive stride");
    return {Kind::subsample, 1, h, w, 0, row, column};
}

int ChannelPlacement::factor() const {
    require(stride_t > 0 && stride_h > 0 && stride_w > 0,
            "channel-placement strides must be positive");
    return i32(checked_product({stride_t, stride_h, stride_w}, "channel-placement factor"),
               "channel-placement factor");
}

std::vector<std::uint32_t> ChannelPlacement::permutation(int out_channels) const {
    const int placement_factor = factor();
    const int group =
        kind == Kind::space_to_depth || kind == Kind::subsample ? 1 : placement_factor;
    require(out_channels > 0 && out_channels % group == 0,
            std::to_string(out_channels) + " output channels do not split into groups of " +
                std::to_string(group));
    const int channels = out_channels / group;
    std::vector<std::uint32_t> sources(static_cast<std::size_t>(out_channels));
    for (int stored = 0; stored < out_channels; ++stored) {
        const int sub = stored / channels;
        const int channel = stored % channels;
        const int dh = (sub / stride_w) % stride_h;
        const int dw = sub % stride_w;
        int source = stored;
        if (kind == Kind::depth_to_space) {
            source = channel * group + sub;
        } else if (kind == Kind::unpatchify) {
            source = channel * group + dw * stride_h + dh;
        }
        sources[static_cast<std::size_t>(stored)] = static_cast<std::uint32_t>(source);
    }
    return sources;
}

product::Placement ChannelPlacement::product_placement(const VolumeShape& grid,
                                                       int out_channels) const {
    require((kind == Kind::depth_to_space && drop_rows == 0) || kind == Kind::unpatchify,
            "a product places its outputs as a depth-to-space without dropped rows or an "
            "unpatchify");
    const int group = factor();
    require(out_channels > 0 && out_channels % group == 0 && grid.height > 0 && grid.width > 0,
            std::to_string(out_channels) + " outputs do not place on " + grid.describe());
    return {u32(grid.height, "placed height"),
            u32(grid.width, "placed width"),
            static_cast<std::uint32_t>(stride_t),
            static_cast<std::uint32_t>(stride_h),
            static_cast<std::uint32_t>(stride_w),
            static_cast<std::uint32_t>(out_channels / group),
            drops_first_frame() ? 1u : 0u,
            u32(checked_product({grid.height, stride_h}, "placed height"), "placed height"),
            u32(checked_product({grid.width, stride_w}, "placed width"), "placed width")};
}

VolumeShape ChannelPlacement::output_shape(const VolumeShape& conv_output) const {
    const int group = factor();
    require(conv_output.frames > 0 && conv_output.height > 0 && conv_output.width > 0 &&
                conv_output.channels > 0 && drop_rows >= 0 && drop_rows < stride_h,
            "channel placement requires a positive volume and a valid row drop");
    if (kind == Kind::subsample) {
        require(row_phase >= 0 && row_phase < stride_h && column_phase >= 0 &&
                    column_phase < stride_w && conv_output.height > row_phase &&
                    conv_output.width > column_phase,
                "a subsample's phases lie below its strides and inside " + conv_output.describe());
        return {conv_output.frames, (conv_output.height - row_phase + stride_h - 1) / stride_h,
                (conv_output.width - column_phase + stride_w - 1) / stride_w, conv_output.channels};
    }
    if (kind == Kind::space_to_depth) {
        // One frame stands for every time slot; several divide by the time stride.
        require((conv_output.frames == 1 || conv_output.frames % stride_t == 0) &&
                    conv_output.height % stride_h == 0 && conv_output.width % stride_w == 0,
                "space-to-depth takes one frame, or frames its time stride divides, with sides "
                "its strides divide, not " +
                    conv_output.describe());
        return {conv_output.frames == 1 ? 1 : conv_output.frames / stride_t,
                conv_output.height / stride_h, conv_output.width / stride_w,
                checked_product({conv_output.channels, group}, "space-to-depth channels")};
    }
    require(conv_output.channels % group == 0, "output channels do not divide by their placement");
    return {checked_product({conv_output.frames, stride_t}, "placed frames") -
                (drops_first_frame() ? 1 : 0),
            checked_product({conv_output.height, stride_h}, "placed height") - drop_rows,
            checked_product({conv_output.width, stride_w}, "placed width"),
            conv_output.channels / group};
}

WinogradConv3d::WinogradConv3d(runtime::Gpu& gpu, const WinogradKernels& kernels,
                               const TensorView& weight, const TensorView& bias,
                               const Options& options, std::string_view label)
    : kernels_(kernels), options_(options), label_(label), weight_(weight) {
    const bool kernel_3d =
        weight.rank == 5 && weight.dim(2) == 3 && weight.dim(3) == 3 && weight.dim(4) == 3;
    const bool kernel_2d = weight.rank == 4 && weight.dim(2) == 3 && weight.dim(3) == 3;
    require((kernel_3d || kernel_2d) && weight.is_dense() && weight.address != 0 &&
                (weight.dtype == DType::bf16 || weight.dtype == DType::f16 ||
                 weight.dtype == DType::f32),
            label_ +
                ": the weight must be dense BF16, F16 or F32 [COUT, CIN, 3, 3, 3] or "
                "[COUT, CIN, 3, 3], not " +
                weight.describe());
    require(!options.sum_taps || kernel_3d,
            label_ + ": summing temporal taps needs a [COUT, CIN, 3, 3, 3] weight, not " +
                weight.describe());
    require(!options.causal_time || (kernel_3d && !options.sum_taps && !options.zero_time_edges),
            label_ + ": a convolution causal in time needs three temporal taps, repeated not zero");
    require(!options.repeat_first_frame || options.causal_time,
            label_ + ": repeating the first frame is part of a convolution causal in time");
    weight_taps_ = kernel_3d ? 3 : 1;
    taps_count_ = kernel_3d && !options.sum_taps ? 3 : 1;
    require(
        weight.dim(0) > 0 && weight.dim(1) > 0 && weight.dim(0) <= kI32 && weight.dim(1) <= kI32,
        label_ + ": channels must be positive and fit 32 bits");
    require(weight.address % runtime::dtype_size(weight.dtype) == 0,
            label_ + ": the filter weight needs scalar alignment");
    out_channels_ = static_cast<int>(weight.dim(0));
    in_channels_ = static_cast<int>(weight.dim(1));
    require(bias.rank == 1 && bias.dim(0) == out_channels_ && bias.is_dense() &&
                bias.address != 0 &&
                (bias.dtype == DType::bf16 || bias.dtype == DType::f16 || bias.dtype == DType::f32),
            label_ + ": the bias must be dense BF16, F16 or F32 [" + std::to_string(out_channels_) +
                "] on the GPU, not " + bias.describe());
    require(options.filter_slab >= 0, label_ + ": the filter slab cannot be negative");
    require(!options.pixel_norm || in_channels_ % 4 == 0,
            label_ + ": PixelNorm needs a multiple of 4 input channels, not " +
                std::to_string(in_channels_));
    const auto filter_bytes = static_cast<std::size_t>(checked_product(
        {taps_count_, kPlanes, in_channels_,
         options.filter_slab == 0 ? out_channels_ : std::min(options.filter_slab, out_channels_),
         2},
        "Winograd filter bytes"));

    bias_source_ = bias;
    bias_order_ = options.placement.permutation(out_channels_);
    permutation_ =
        gpu.new_buffer(bias_order_.size() * sizeof(std::uint32_t), runtime::Storage::shared,
                       runtime::Residency::weights, label_ + " channel order");
    permutation_.bytes().copy_from(
        std::as_bytes(std::span(bias_order_)).first(bias_order_.size() * sizeof(std::uint32_t)));
    bias_ = gpu.new_buffer(bias_order_.size() * sizeof(float), runtime::Storage::shared,
                           runtime::Residency::weights, label_ + " bias");
    if (options.filter_slab == 0) {
        taps_ = gpu.new_buffer(filter_bytes, runtime::Storage::gpu_only,
                               runtime::Residency::weights, label_ + " Winograd filters");
    }
}

const runtime::Pipeline& WinogradConv3d::filter_pipeline() const {
    switch (weight_.dtype) {
        case DType::bf16:
            return kernels_.filter_bf16;
        case DType::f16:
            return kernels_.filter_f16;
        default:
            return kernels_.filter_f32;
    }
}

void WinogradConv3d::prepare(CommandBuffer& commands) const {
    // Stored channel k takes given channel bias_order_[k], as the filters' output channels do.
    const std::int64_t column[] = {out_channels_, 1};
    encode_map(
        kernels_.values, commands,
        TensorView::dense(bias_source_.dtype, column, bias_source_.address, bias_source_.host),
        runtime::view(bias_, DType::f32, {out_channels_, 1}), {}, bias_order_);
    prepared_ = true;
    if (!taps_.valid()) {
        return;
    }
    const vd::FilterParams params{
        static_cast<std::uint32_t>(in_channels_), 0, static_cast<std::uint32_t>(out_channels_),
        static_cast<std::uint32_t>(taps_count_), static_cast<std::uint32_t>(weight_taps_)};
    commands.barrier();
    commands.bind(vd::kFilterWeight, weight_.address);
    commands.bind(vd::kFilterPermutation, permutation_.gpu_address());
    commands.bind(vd::kFilterOutput, taps_.gpu_address());
    commands.bind_constant(vd::kFilterParams, params);
    commands.dispatch(filter_pipeline(),
                      {groups(out_channels_, 32), groups(in_channels_, 8),
                       static_cast<std::uint32_t>(taps_count_)},
                      {32, 8, 1});
}

VolumeShape WinogradConv3d::output_shape(const VolumeShape& input) const {
    require(input.channels == in_channels_, label_ + ": an input of " +
                                                std::to_string(input.channels) + " channels, not " +
                                                std::to_string(in_channels_));
    return options_.placement.output_shape(
        {output_frames(input), input.height, input.width, out_channels_});
}

std::size_t WinogradConv3d::filter_scratch_bytes() const {
    if (options_.filter_slab == 0) {
        return 0;
    }
    const auto slab = std::min(options_.filter_slab, out_channels_);
    return static_cast<std::size_t>(checked_product({taps_count_, kPlanes, in_channels_, slab, 2},
                                                    "Winograd filter scratch bytes"));
}

std::int64_t WinogradConv3d::front_frames() const noexcept {
    if (taps_count_ != 3) {
        return 0;
    }
    if (!options_.causal_time) {
        return 1;
    }
    return options_.repeat_first_frame ? 3 : 2;
}

std::int64_t WinogradConv3d::output_frames(const VolumeShape& input) const {
    return checked_sum({input.frames, options_.repeat_first_frame ? 1 : 0},
                       "Winograd output frames");
}

std::int64_t WinogradConv3d::padded_frames(const VolumeShape& input) const {
    // The output's frames and two more, the taps' reach: centered, one on each side; causal,
    // both before the first.
    return checked_sum({output_frames(input), taps_count_ == 3 ? 2 : 0}, "padded Winograd frames");
}

std::size_t WinogradConv3d::normalized_bytes(const VolumeShape& input, int band_rows) const {
    if (!options_.pixel_norm) {
        return 0;
    }
    // A band of n tile rows reads 6n + 2 input rows: one above and one below its outputs, or two
    // above them for a causal convolution.
    require(band_rows > 0 && input.height > 0, "normalized bands need positive rows and height");
    const auto rows = std::min(
        input.height, checked_sum({checked_product({kWinogradTile, band_rows}, "band rows"), 2},
                                  "band input rows"));
    return static_cast<std::size_t>(checked_product(
        {input.frames, rows, input.width, in_channels_, 2}, "normalized Winograd bytes"));
}

WinogradConv3d::Bands WinogradConv3d::bands(const VolumeShape& input, std::size_t budget) const {
    require(input.frames > 0 && input.height > 0 && input.width > 0,
            label_ + ": an empty input " + input.describe());
    const std::int64_t slab =
        options_.filter_slab == 0 ? out_channels_ : std::min(options_.filter_slab, out_channels_);
    const std::int64_t tile_rows = tiles(input.height);
    const std::int64_t tile_cols = tiles(input.width);
    const std::int64_t transformed_size = options_.fp32_transform ? 4 : 2;
    const auto transformed_row =
        checked_product({kPlanes, padded_frames(input), tile_cols, in_channels_, transformed_size},
                        "Winograd transformed row bytes");
    const auto product_row = checked_product({kPlanes, output_frames(input), tile_cols, slab, 4},
                                             "Winograd product row bytes");
    const std::size_t fit = std::min(budget / transformed_row, budget / product_row);
    const auto rows = static_cast<int>(std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::min<std::size_t>(fit, kI32)), 1, tile_rows));
    return {rows,
            static_cast<std::size_t>(
                checked_product({transformed_row, rows}, "Winograd transformed band bytes")),
            static_cast<std::size_t>(
                checked_product({product_row, rows}, "Winograd product band bytes"))};
}

void WinogradConv3d::encode(CommandBuffer& commands, const TensorView& input,
                            const TensorView& output, const TensorView* residual,
                            const WinogradScratch& scratch, int band_rows) const {
    require(prepared_, label_ + ": prepare() must run before the first encode()");
    // An FP32 input is read through PixelNorm, whose normalized rows are FP16.
    require((is_f16_dense(input, 4) || (options_.pixel_norm && is_activation(input, 4))) &&
                input.dim(3) == in_channels_ && input.numel() > 0,
            label_ + ": the input must be dense F16 [F, H, W, " + std::to_string(in_channels_) +
                "], or F32 with PixelNorm, not " + input.describe());
    const VolumeShape shape = VolumeShape::of(input);
    const VolumeShape destination = output_shape(shape);
    const std::int64_t out_frames = output_frames(shape);
    require(is_activation(output, 4) && VolumeShape::of(output) == destination,
            label_ + ": the output must be dense F16 or F32 " + destination.describe() + ", not " +
                output.describe());
    if (residual != nullptr) {
        require(is_activation(*residual, 4) && residual->dtype == output.dtype &&
                    residual->same_shape(output),
                label_ + ": the residual must be dense " +
                    std::string(runtime::dtype_name(output.dtype)) + " " + destination.describe() +
                    ", not " + residual->describe());
    }
    const std::int64_t tile_rows = tiles(shape.height);
    const std::int64_t tile_cols = tiles(shape.width);
    // The input transform uses signed pixel coordinates, including the tile's padded border.
    i32(checked_sum({checked_product({tile_rows - 1, kWinogradTile}, "last tile row"), 7},
                    "last transformed row"),
        "last transformed row");
    i32(checked_sum({checked_product({tile_cols - 1, kWinogradTile}, "last tile column"), 7},
                    "last transformed column"),
        "last transformed column");
    i32(checked_product({out_frames, options_.placement.stride_t}, "placed frame extent") - 1,
        "last placed frame");
    i32(checked_product({shape.height, options_.placement.stride_h}, "placed row extent") - 1,
        "last placed row");
    require(band_rows >= 1 && band_rows <= tile_rows, label_ + ": " + std::to_string(band_rows) +
                                                          " tile rows per band, of " +
                                                          std::to_string(tile_rows));
    const std::int64_t slab =
        options_.filter_slab == 0 ? out_channels_ : std::min(options_.filter_slab, out_channels_);
    const Bands need = bands(shape, 0);  // one row's bytes, scaled below
    const auto transformed_bytes = static_cast<std::size_t>(
        checked_product({static_cast<std::int64_t>(need.transformed_bytes), band_rows},
                        "Winograd transformed band bytes"));
    const auto product_bytes = static_cast<std::size_t>(checked_product(
        {static_cast<std::int64_t>(need.product_bytes), band_rows}, "Winograd product band bytes"));
    require(scratch.transformed.valid() && scratch.product.valid() &&
                scratch.transformed.size() >= transformed_bytes &&
                scratch.product.size() >= product_bytes,
            label_ + ": the Winograd scratch is smaller than a band of " +
                std::to_string(band_rows) + " tile rows needs");
    const bool transient = options_.filter_slab != 0;
    require(
        !transient || (scratch.filters.valid() && scratch.filters.size() >= filter_scratch_bytes()),
        label_ + ": the filter scratch is smaller than a slab needs");
    require(transient || taps_.valid(), label_ + ": no transformed filters");
    const bool normalize = options_.pixel_norm.has_value();
    require(!normalize || input.address % (input.dtype == DType::f32 ? 16 : 8) == 0,
            "normalized convolution input needs four-element vector alignment");
    require(!normalize || (scratch.normalized.valid() &&
                           scratch.normalized.size() >= normalized_bytes(shape, band_rows)),
            label_ + ": the normalized-row scratch is smaller than a band of " +
                std::to_string(band_rows) + " tile rows needs");
    // matmul2d takes 32-bit extents.
    const auto padded_rows =
        checked_product({padded_frames(shape), band_rows, tile_cols}, "Winograd padded tile rows");
    require(padded_rows <= kI32, label_ + ": a band of " + std::to_string(padded_rows) +
                                     " tiles exceeds matmul2d's 32-bit extents");
    // The transforms index within a frame, and within a band's planes, in 32 bits.
    require(checked_product({shape.height, shape.width, in_channels_},
                            "Winograd input frame elements") <= kU32 &&
                checked_product({destination.height, destination.width, destination.channels},
                                "Winograd output frame elements") <= kU32,
            label_ + ": a frame of " + shape.describe() + " or " + destination.describe() +
                " exceeds the transforms' 32-bit offsets");
    require(checked_product({kPlanes, padded_rows, in_channels_},
                            "Winograd transformed band elements") <= kU32 &&
                checked_product({kPlanes, out_frames, band_rows, tile_cols, slab},
                                "Winograd product band elements") <= kU32,
            label_ + ": a band of " + std::to_string(band_rows) +
                " tile rows exceeds the transforms' 32-bit offsets");

    const auto channels_per_group =
        static_cast<std::uint32_t>(std::min<std::int64_t>(in_channels_, kMaxThreadsX));
    const runtime::Pipeline& input_pipeline =
        options_.fp32_transform ? kernels_.input_f32 : kernels_.input_f16;
    const runtime::Pipeline& tap_sum =
        taps_count_ == 3
            ? (options_.fp32_transform ? kernels_.tap_sum_f32 : kernels_.tap_sum)
            : (options_.fp32_transform ? kernels_.tap_sum_single_f32 : kernels_.tap_sum_single);
    const std::int64_t pad_top = options_.causal ? 2 : 1;
    const std::int64_t time_pad = front_frames();
    const bool fp32_output = output.dtype == DType::f32;
    const runtime::Pipeline& output_pipeline =
        residual != nullptr
            ? (fp32_output ? kernels_.output_residual_f32 : kernels_.output_residual)
            : (fp32_output ? kernels_.output_plain_f32 : kernels_.output_plain);
    const ChannelPlacement& placement = options_.placement;

    for (std::int64_t start = 0; start < out_channels_; start += slab) {
        const std::int64_t width = std::min(slab, out_channels_ - start);
        std::uint64_t filters = taps_.valid() ? taps_.gpu_address() : 0;
        if (transient) {
            filters = scratch.filters.gpu_address();
            const vd::FilterParams params{
                static_cast<std::uint32_t>(in_channels_), static_cast<std::uint32_t>(start),
                static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(taps_count_),
                static_cast<std::uint32_t>(weight_taps_)};
            commands.barrier();
            commands.bind(vd::kFilterWeight, weight_.address);
            commands.bind(vd::kFilterPermutation, permutation_.gpu_address());
            commands.bind(vd::kFilterOutput, filters);
            commands.bind_constant(vd::kFilterParams, params);
            commands.dispatch(filter_pipeline(),
                              {groups(width, 32), groups(in_channels_, 8),
                               static_cast<std::uint32_t>(taps_count_)},
                              {32, 8, 1});
        }
        for (std::int64_t band = 0; band < tile_rows; band += band_rows) {
            const std::int64_t rows = std::min<std::int64_t>(band_rows, tile_rows - band);
            // The transform reads the whole input, or the rows this band reads normalized into
            // scratch: from pad_top rows above its first output row to 2 - pad_top below its
            // last.
            std::uint64_t source = input.address;
            std::int64_t source_row0 = 0;
            std::int64_t source_rows = shape.height;
            if (normalize) {
                source_row0 = std::max<std::int64_t>(0, kWinogradTile * band - pad_top);
                source_rows = std::min<std::int64_t>(shape.height,
                                                     kWinogradTile * (band + rows) + 2 - pad_top) -
                              source_row0;
                const TensorView normalized =
                    runtime::view(scratch.normalized, DType::f16,
                                  {shape.frames, source_rows, shape.width, shape.channels});
                encode_pixel_norm_silu_rows(kernels_, commands, input, source_row0, source_rows,
                                            normalized, *options_.pixel_norm);
                source = normalized.address;
            }
            const vd::InputParams input_params{static_cast<std::uint32_t>(in_channels_),
                                               u32(shape.frames, "frames"),
                                               u32(shape.height, "height"),
                                               u32(shape.width, "width"),
                                               static_cast<std::uint32_t>(rows),
                                               static_cast<std::uint32_t>(band),
                                               static_cast<std::uint32_t>(tile_cols),
                                               static_cast<std::uint32_t>(source_row0),
                                               static_cast<std::uint32_t>(source_rows),
                                               static_cast<std::uint32_t>(pad_top),
                                               static_cast<std::uint32_t>(time_pad),
                                               options_.zero_time_edges ? 1u : 0u,
                                               u32(padded_frames(shape), "padded frames")};
            commands.barrier();
            commands.bind(vd::kInputSource, source);
            commands.bind(vd::kInputTransformed, scratch.transformed.gpu_address());
            commands.bind_constant(vd::kInputParams, input_params);
            commands.dispatch(
                input_pipeline,
                {groups(in_channels_, channels_per_group), static_cast<std::uint32_t>(tile_cols),
                 u32(padded_frames(shape) * rows, "padded frames times band rows")},
                {channels_per_group, 1, 1});

            const std::int64_t m = out_frames * rows * tile_cols;
            const vd::TapSumParams tap_params{
                static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(width),
                static_cast<std::uint32_t>(in_channels_),
                static_cast<std::uint32_t>(padded_frames(shape) * rows * tile_cols),
                static_cast<std::uint32_t>(rows * tile_cols)};
            commands.barrier();
            commands.bind(vd::kTapSumTransformed, scratch.transformed.gpu_address());
            commands.bind(vd::kTapSumFilters, filters);
            commands.bind(vd::kTapSumProduct, scratch.product.gpu_address());
            commands.bind_constant(vd::kTapSumParams, tap_params);
            commands.dispatch(tap_sum, {groups(width, 32), groups(m, 32), kPlanes}, {32, 1, 1});

            // Space-to-depth: one frame stored in every time slot, or frame f to f / t.
            const bool subsample = placement.kind == ChannelPlacement::Kind::subsample;
            std::uint32_t space_to_depth = 0u;
            if (placement.kind == ChannelPlacement::Kind::space_to_depth) {
                space_to_depth = out_frames == 1 ? 1u : 2u;
            }
            const vd::OutputParams output_params{
                static_cast<std::uint32_t>(width),
                static_cast<std::uint32_t>(start),
                u32(out_frames, "frames"),
                u32(shape.height, "height"),
                u32(shape.width, "width"),
                static_cast<std::uint32_t>(rows),
                static_cast<std::uint32_t>(band),
                static_cast<std::uint32_t>(tile_cols),
                static_cast<std::uint32_t>(destination.channels),
                static_cast<std::uint32_t>(placement.stride_t),
                static_cast<std::uint32_t>(placement.stride_h),
                static_cast<std::uint32_t>(placement.stride_w),
                placement.drops_first_frame() ? 1u : 0u,
                u32(destination.height, "output height"),
                u32(destination.width, "output width"),
                static_cast<std::uint32_t>(placement.drop_rows),
                space_to_depth,
                subsample ? 1u : 0u,
                static_cast<std::uint32_t>(placement.row_phase),
                static_cast<std::uint32_t>(placement.column_phase)};
            const auto out_per_group =
                static_cast<std::uint32_t>(std::min<std::int64_t>(width, kMaxThreadsX));
            commands.barrier();
            commands.bind(vd::kOutputProduct, scratch.product.gpu_address());
            commands.bind(vd::kOutputBias, bias_.gpu_address());
            commands.bind(vd::kOutputTarget, output.address);
            commands.bind(vd::kOutputResidual,
                          residual != nullptr ? residual->address : output.address);
            commands.bind_constant(vd::kOutputParams, output_params);
            commands.dispatch(output_pipeline,
                              {groups(width, out_per_group), static_cast<std::uint32_t>(tile_cols),
                               u32(out_frames * rows, "frames times band rows")},
                              {out_per_group, 1, 1});
        }
    }
}

}  // namespace kinomtl::kernels
