// The Winograd convolution (winograd.hpp) on the GPU against CPU loops in double, every way a conv
// VAE runs it: plain, with PixelNorm and SiLU applied band by band into scratch, a residual
// added in place, with depth-to-space and unpatchify placement, with filters transformed per call
// in slabs, in several bands, and over a single frame; normalized by band, it equals a plain
// convolution of the input normalized whole, bit for bit. Its 3x3 form causal along height or not,
// on each frame alone; zero padding in time instead of repeated frames; a 3x3 convolution of
// each frame placed by depth-to-space; the audio encoder's two input channels and its strided
// outputs, one phase of rows and columns kept; and the video encoder's, causal in time over
// several frames, with the first frame taken once more and space-to-depth over the frames. Then
// PixelNorm and SiLU as a pass of their own over a run of pixels and over a band's rows, each
// against the exact result.
#include "engine/kernels/winograd.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/kernels/winograd_reference.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using kernels::ChannelPlacement;
using kernels::VolumeShape;
using kernels::WinogradConv3d;
using kernels::WinogradKernels;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using runtime::TensorView;
using test::Deviation;
using test::from_bf16;
using test::nan_buffer;
using test::normal_values;
using test::Stored;
using test::to_bf16;
using test::upload;

using test::kWinogradMaxRelative;
using test::kWinogradRmsRelative;

struct ConvCase {
    const char* name;
    VolumeShape input;
    int out_channels;
    ChannelPlacement placement;
    bool normalize;  // PixelNorm and SiLU on the input, band by band
    bool residual;
    int filter_slab;
    int band_rows;  // 0: every tile row in one band
    DType weight_dtype;
    std::uint64_t seed;
    bool two_d = false;         // a 3x3 weight, convolving each frame alone
    bool causal = false;        // two rows of padding above and none below
    bool zero_time = false;     // zeros before the first frame and after the last
    bool causal_time = false;   // two copies of the first frame before it, none after the last
    bool repeat_first = false;  // with causal_time, the first frame taken once more
};

void check_conv(runtime::Gpu& gpu, const WinogradKernels& kernels, const ConvCase& c) {
    const VolumeShape& shape = c.input;
    const auto in_count = static_cast<std::size_t>(shape.elements());
    const int taps = c.two_d ? 9 : 27;
    const auto weight_count = static_cast<std::size_t>(c.out_channels * shape.channels * taps);
    // Inputs at 3x scale, so PixelNorm has something to undo; weights scaled so outputs are about
    // unit size, as a trained layer's are.
    const Stored x = normal_values(in_count, c.normalize ? 3.0f : 1.0f, DType::f16, c.seed);
    const Stored weight =
        normal_values(weight_count, static_cast<float>(1.0 / std::sqrt(taps * shape.channels)),
                      c.weight_dtype, c.seed + 1);
    const Stored bias =
        normal_values(static_cast<std::size_t>(c.out_channels), 0.1f, DType::bf16, c.seed + 2);

    Buffer x_buffer = upload(gpu, x.bits, "conv input");
    Buffer w_buffer = upload(gpu, weight.bits, "conv weight", Residency::weights);
    Buffer b_buffer = upload(gpu, bias.bits, "conv bias", Residency::weights);
    const TensorView w_view =
        c.two_d
            ? runtime::view(w_buffer, c.weight_dtype, {c.out_channels, shape.channels, 3, 3})
            : runtime::view(w_buffer, c.weight_dtype, {c.out_channels, shape.channels, 3, 3, 3});
    const TensorView b_view = runtime::view(b_buffer, DType::bf16, {c.out_channels});
    const TensorView x_view = runtime::view(x_buffer, DType::f16, shape.extents());
    const int all_rows = static_cast<int>((shape.height + 5) / 6);
    const int band_rows = c.band_rows > 0 ? c.band_rows : all_rows;

    VolumeShape out_shape;
    Stored residual;
    // One run of the convolution with the given banding and filter slabs; its output's bits. With
    // `prenormalize`, a normalized case normalizes the whole input first and convolves the result
    // without PixelNorm.
    const auto run = [&](int rows, int filter_slab, bool prenormalize) {
        const std::optional<float> pixel_norm =
            c.normalize && !prenormalize ? std::optional<float>(1e-8f) : std::nullopt;
        const WinogradConv3d conv(gpu, kernels, w_view, b_view,
                                  {c.placement, filter_slab, false, pixel_norm, c.causal,
                                   c.zero_time, false, c.causal_time, c.repeat_first},
                                  c.name);
        out_shape = conv.output_shape(shape);
        const auto out_count = static_cast<std::size_t>(out_shape.elements());
        Buffer out_buffer;
        if (c.residual) {
            residual = normal_values(out_count, 1.0f, DType::f16, c.seed + 3);
            out_buffer = upload(gpu, residual.bits, "conv output");
        } else {
            out_buffer = nan_buffer(gpu, out_count, "conv output");
        }
        const WinogradConv3d::Bands one_row = conv.bands(shape, 0);
        kernels::WinogradScratch scratch;
        scratch.transformed = gpu.new_buffer(one_row.transformed_bytes * rows, Storage::gpu_only,
                                             Residency::activations, "transformed input");
        scratch.product = gpu.new_buffer(one_row.product_bytes * rows, Storage::gpu_only,
                                         Residency::activations, "product");
        if (conv.filter_scratch_bytes() > 0) {
            scratch.filters = gpu.new_buffer(conv.filter_scratch_bytes(), Storage::gpu_only,
                                             Residency::activations, "filter slab");
        }
        if (pixel_norm) {
            scratch.normalized =
                gpu.new_buffer(conv.normalized_bytes(shape, rows), Storage::gpu_only,
                               Residency::activations, "normalized band rows");
        }
        Buffer t_buffer = nan_buffer(gpu, in_count, "separately normalized input");
        runtime::CommandBuffer prep = gpu.begin("prepare filters");
        conv.prepare(prep);
        gpu.commit(prep);
        runtime::CommandBuffer commands = gpu.begin(c.name);
        const TensorView out_view = runtime::view(out_buffer, DType::f16, out_shape.extents());
        const TensorView t_view = runtime::view(t_buffer, DType::f16, shape.extents());
        const TensorView* residual_view = c.residual ? &out_view : nullptr;
        if (c.normalize && prenormalize) {
            kernels::encode_pixel_norm_silu_rows(kernels, commands, x_view, 0, shape.height, t_view,
                                                 1e-8f);
            conv.encode(commands, t_view, out_view, residual_view, scratch, rows);
        } else {
            conv.encode(commands, x_view, out_view, residual_view, scratch, rows);
        }
        gpu.wait(gpu.commit(commands));
        const auto bits = out_buffer.bytes().values<std::uint16_t>();
        return std::vector<std::uint16_t>(bits.begin(), bits.begin() + out_count);
    };

    const std::vector<std::uint16_t> output = run(band_rows, c.filter_slab, false);
    std::vector<double> conv_in = test::conv_input(x.values, shape, c.normalize);
    // The first frame taken once more, before a causal convolution.
    VolumeShape read_shape = shape;
    if (c.repeat_first) {
        const auto frame = static_cast<std::ptrdiff_t>(shape.height * shape.width * shape.channels);
        const std::vector<double> first(conv_in.begin(), conv_in.begin() + frame);
        conv_in.insert(conv_in.begin(), first.begin(), first.end());
        read_shape.frames += 1;
    }
    const VolumeShape conv_shape{read_shape.frames, shape.height, shape.width, c.out_channels};
    const test::TimeEdges edges = c.causal_time ? test::TimeEdges::causal
                                  : c.zero_time ? test::TimeEdges::zeros
                                                : test::TimeEdges::copies;
    std::vector<double> exact =
        test::place_exact(c.two_d ? test::conv2d_exact(conv_in, shape, weight.values, bias.values,
                                                       c.out_channels, c.causal)
                                  : test::conv_exact(conv_in, read_shape, weight.values,
                                                     bias.values, c.out_channels, edges),
                          conv_shape, c.placement, out_shape);
    if (c.residual) {
        for (std::size_t index = 0; index < exact.size(); ++index) {
            exact[index] += residual.values[index];
        }
    }
    const Deviation error =
        test::measure(runtime::HostBytes(std::as_bytes(std::span(output))), exact);
    std::print(
        "{}: {} -> {}, band rows {:d}: max |error| {:.3g} of max |exact| {:.3g} ({:.3g}), rms "
        "error {:.3g} of rms {:.3g} ({:.3g})\n",
        c.name, shape.describe().c_str(), out_shape.describe().c_str(), band_rows, error.max_abs,
        error.max_ref, error.max_abs / error.max_ref, error.rms, error.ref_rms,
        error.rms / error.ref_rms);
    KINOMTL_EXPECT(error.finite, std::string(c.name) + ": an output is not finite");
    KINOMTL_EXPECT(error.max_abs <= kWinogradMaxRelative * error.max_ref,
                   std::string(c.name) + ": the largest error is too large");
    KINOMTL_EXPECT(error.rms <= kWinogradRmsRelative * error.ref_rms,
                   std::string(c.name) + ": the RMS error is too large");

    // Bands and slabs change which dispatch computes an output, never its arithmetic.
    if (band_rows != all_rows || c.filter_slab != 0) {
        KINOMTL_EXPECT(output == run(all_rows, 0, false),
                       std::string(c.name) +
                           ": the output differs from one band with resident "
                           "filters");
    }
    // Each band normalizes its rows as a pass over the whole input would.
    if (c.normalize) {
        KINOMTL_EXPECT(output == run(all_rows, 0, true),
                       std::string(c.name) +
                           ": the output differs from the convolution of the "
                           "input normalized whole");
    }
}

// PixelNorm and SiLU in a pass of their own over one run of 37 pixels: each value normalized by
// its pixel's exact factor and passed through SiLU, within one FP16 rounding (and an eighth for
// the FP32 arithmetic) of the exact value, at a width that leaves most of a simdgroup idle and at
// the decoder's widest. FP32 sums of squares and a precise root keep the factor exact enough.
void check_pixel_norm_silu(runtime::Gpu& gpu, const WinogradKernels& kernels, std::int64_t channels,
                           std::uint64_t seed) {
    constexpr std::int64_t kPixels = 37;
    const Stored x =
        normal_values(static_cast<std::size_t>(kPixels * channels), 3.0f, DType::f16, seed);
    Buffer x_buffer = upload(gpu, x.bits, "norm input");
    Buffer out_buffer = nan_buffer(gpu, x.bits.size(), "norm output");
    runtime::CommandBuffer commands = gpu.begin("pixel norm silu");
    kernels::encode_pixel_norm_silu_rows(
        kernels, commands, runtime::view(x_buffer, DType::f16, {1, 1, kPixels, channels}), 0, 1,
        runtime::view(out_buffer, DType::f16, {1, 1, kPixels, channels}), 1e-8f);
    gpu.wait(gpu.commit(commands));
    const VolumeShape shape{1, 1, kPixels, channels};
    const std::vector<double> exact = test::conv_input(x.values, shape, true);
    const test::Fp16Agreement agreement = test::compare_fp16(
        out_buffer.bytes().subspan(0, (exact.size()) * sizeof(_Float16)).values<_Float16>(), exact);
    std::print("pixel norm silu, {:d} channels: worst error {:.3f} of the tolerance\n",
               static_cast<long long>(channels), agreement.worst);
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   "pixel norm silu with " + std::to_string(channels) + " channels: element " +
                       std::to_string(agreement.worst_index) + " is wrong");
}

// PixelNorm and SiLU of rows 2 to 5 of each of three frames into a dense band: every output pixel
// is its source pixel's exact value, within the same tolerance. A wrong row,
// frame stride or offset reads another pixel, wrong by the size of a value.
void check_pixel_norm_silu_rows(runtime::Gpu& gpu, const WinogradKernels& kernels,
                                std::uint64_t seed) {
    const VolumeShape shape{3, 7, 5, 16};
    constexpr std::int64_t kFirstRow = 2, kRows = 4;
    const VolumeShape band{shape.frames, kRows, shape.width, shape.channels};
    const Stored x =
        normal_values(static_cast<std::size_t>(shape.elements()), 3.0f, DType::f16, seed);
    Buffer x_buffer = upload(gpu, x.bits, "norm rows input");
    Buffer out_buffer =
        nan_buffer(gpu, static_cast<std::size_t>(band.elements()), "norm rows output");
    runtime::CommandBuffer commands = gpu.begin("pixel norm silu rows");
    kernels::encode_pixel_norm_silu_rows(
        kernels, commands, runtime::view(x_buffer, DType::f16, shape.extents()), kFirstRow, kRows,
        runtime::view(out_buffer, DType::f16, band.extents()), 1e-8f);
    gpu.wait(gpu.commit(commands));
    const std::vector<double> all = test::conv_input(x.values, shape, true);
    std::vector<double> exact;
    exact.reserve(static_cast<std::size_t>(band.elements()));
    for (std::int64_t f = 0; f < shape.frames; ++f) {
        for (std::int64_t r = kFirstRow; r < kFirstRow + kRows; ++r) {
            const auto row =
                static_cast<std::size_t>(((f * shape.height + r) * shape.width) * shape.channels);
            const auto count = static_cast<std::size_t>(shape.width * shape.channels);
            exact.insert(exact.end(), all.begin() + static_cast<std::ptrdiff_t>(row),
                         all.begin() + static_cast<std::ptrdiff_t>(row + count));
        }
    }
    const test::Fp16Agreement agreement = test::compare_fp16(
        out_buffer.bytes().subspan(0, (exact.size()) * sizeof(_Float16)).values<_Float16>(), exact);
    std::print("pixel norm silu, rows {:d} to {:d} of {}: worst error {:.3f} of the tolerance\n",
               static_cast<long long>(kFirstRow), static_cast<long long>(kFirstRow + kRows - 1),
               shape.describe().c_str(), agreement.worst);
    KINOMTL_EXPECT(
        agreement.all_finite && agreement.worst <= 1.0,
        "pixel norm silu rows: element " + std::to_string(agreement.worst_index) + " is wrong");
}

using test::thrown;

// These commands are never submitted, including when a malformed call is accepted.
template <class Body>
std::string encoded(runtime::Gpu& gpu, Body body) {
    runtime::CommandBuffer commands = gpu.begin("Winograd admission");
    return thrown([&] { body(commands); });
}

// Shape and placement arithmetic must reject overflow before allocation or narrowing.
void check_size_arithmetic() {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    const VolumeShape small{3, 7, 5, 4};
    const VolumeShape boundary{maximum, 1, 1, 1};
    KINOMTL_EXPECT(small.pixels() == 105 && small.elements() == 420 &&
                       boundary.pixels() == maximum && boundary.elements() == maximum,
                   "volume counts preserve ordinary and signed 64-bit boundary values");
    KINOMTL_EXPECT(thrown([=] { VolumeShape{maximum / 2 + 1, 2, 1, 1}.pixels(); }) != "none" &&
                       thrown([=] { VolumeShape{1, 1, maximum, 2}.elements(); }) != "none" &&
                       thrown([] { VolumeShape{-1, 1, 1, 1}.pixels(); }) != "none",
                   "volume pixel and element counts refuse overflow and negative extents");

    const auto placed = ChannelPlacement::depth_to_space(2, 3, 5, 1);
    const VolumeShape expanded{3, 5, 15, 2};
    const VolumeShape gathered{1, 2, 2, 60};
    const VolumeShape gathered_frames{2, 2, 2, 60};
    KINOMTL_EXPECT(
        placed.factor() == 30 && placed.output_shape({2, 2, 3, 60}) == expanded &&
            ChannelPlacement::space_to_depth(2, 3, 5).output_shape({1, 6, 10, 2}) == gathered &&
            ChannelPlacement::space_to_depth(2, 3, 5).output_shape({4, 6, 10, 2}) ==
                gathered_frames,
        "channel placement keeps the frame drop, row drop and channel order's shape");
    KINOMTL_EXPECT(thrown([] {
                       ChannelPlacement::space_to_depth(2, 3, 5).output_shape({3, 6, 10, 2});
                   }) != "none",
                   "space-to-depth refuses frames its time stride does not divide");
    KINOMTL_EXPECT(
        ChannelPlacement::depth_to_space(1, 1, std::numeric_limits<int>::max()).factor() ==
            std::numeric_limits<int>::max(),
        "a representable signed channel factor is accepted");
    KINOMTL_EXPECT(
        thrown([] { ChannelPlacement::depth_to_space(46341, 46341, 1).factor(); }) != "none" &&
            thrown([] {
                const auto largest = std::numeric_limits<int>::max();
                ChannelPlacement::depth_to_space(largest, largest, largest).factor();
            }) != "none",
        "channel factors refuse both 32-bit narrowing and 64-bit multiplication overflow");
    KINOMTL_EXPECT(
        thrown([=] {
            ChannelPlacement::depth_to_space(2, 1, 1).output_shape({maximum, 1, 1, 2});
        }) != "none" &&
            thrown([=] {
                ChannelPlacement::depth_to_space(1, 2, 1).output_shape({1, maximum, 1, 2});
            }) != "none" &&
            thrown([=] {
                ChannelPlacement::depth_to_space(1, 1, 2).output_shape({1, 1, maximum, 2});
            }) != "none" &&
            thrown([=] {
                ChannelPlacement::space_to_depth(2, 1, 1).output_shape({1, 1, 1, maximum});
            }) != "none",
        "placed frame, row, column and channel extents refuse overflow");
    auto invalid = ChannelPlacement::plain();
    invalid.stride_h = 0;
    KINOMTL_EXPECT(thrown([&] { invalid.output_shape({1, 1, 1, 4}); }) != "none" &&
                       thrown([] {
                           ChannelPlacement::depth_to_space(2, 1, 1).output_shape({1, 1, 1, 3});
                       }) != "none",
                   "invalid strides and nondivisible output channels cannot form a placement");
}

void check_admission(runtime::Gpu& gpu, const WinogradKernels& kernels) {
    // Every allocation is fixed and small. Large shapes below are metadata for refusal only.
    const auto buffer = [&](std::size_t bytes, const char* label) {
        return gpu.new_buffer(bytes, Storage::shared, Residency::activations, label);
    };
    const Buffer input = buffer(512, "admission input");
    const Buffer output = buffer(512, "admission output");
    const Buffer residual = buffer(512, "admission residual");
    const Buffer weights = buffer(4096, "admission weights");
    const Buffer bias = buffer(32, "admission bias");
    for (std::size_t index = 0; index < 8; ++index) {
        bias.bytes().store<float>(index, 0.0f);
    }
    const TensorView bias_view = runtime::view(bias, DType::f32, {8});
    WinogradConv3d::Options options;
    options.filter_slab = 8;
    options.pixel_norm = 1e-8f;
    for (const DType dtype : {DType::bf16, DType::f16, DType::f32}) {
        const TensorView weight =
            runtime::view(weights, dtype, {8, 4, 3, 3, 3}, runtime::dtype_size(dtype));
        KINOMTL_EXPECT(thrown([&] {
                           const WinogradConv3d accepted(gpu, kernels, weight, bias_view, options,
                                                         "aligned weight");
                       }) == "none",
                       "a filter weight needs only its scalar alignment");
        auto bad = weight;
        ++bad.address;
        KINOMTL_EXPECT(thrown([&] {
                           const WinogradConv3d refused(gpu, kernels, bad, bias_view, options,
                                                        "misaligned weight");
                       }).contains("scalar alignment"),
                       "a misaligned filter weight is refused before preparation");
    }
    const TensorView weight = runtime::view(weights, DType::f16, {8, 4, 3, 3, 3}, 2);
    const WinogradConv3d conv(gpu, kernels, weight, bias_view, options, "admission convolution");
    KINOMTL_EXPECT(encoded(gpu,
                           [&](runtime::CommandBuffer& commands) {
                               conv.encode(commands, TensorView{}, TensorView{}, nullptr,
                                           kernels::WinogradScratch{}, 1);
                           })
                       .contains("prepare() must run"),
                   "a convolution refuses to encode before its bias is placed");
    KINOMTL_EXPECT(
        encoded(gpu, [&](runtime::CommandBuffer& commands) { conv.prepare(commands); }) == "none",
        "a convolution prepares its bias and filters");
    const VolumeShape shape{1, 7, 1, 4};
    const auto one_row = conv.bands(shape, 0);
    KINOMTL_EXPECT(one_row.rows == 1 && one_row.transformed_bytes == 1536 &&
                       one_row.product_bytes == 2048 && conv.filter_scratch_bytes() == 12288 &&
                       conv.normalized_bytes(shape, 2) == 56,
                   "the small three-tap convolution reports its exact scratch requirements");
    struct ScratchPart {
        Buffer kernels::WinogradScratch::* member;
        std::size_t bytes;
        const char* name;
    };
    const std::array parts{
        ScratchPart{&kernels::WinogradScratch::transformed, 3072, "transformed"},
        ScratchPart{&kernels::WinogradScratch::product, 4096, "product"},
        ScratchPart{&kernels::WinogradScratch::filters, 12288, "filters"},
        ScratchPart{&kernels::WinogradScratch::normalized, 56, "normalized"},
    };
    kernels::WinogradScratch scratch;
    for (const auto& part : parts) {
        scratch.*part.member =
            gpu.new_buffer(part.bytes, Storage::gpu_only, Residency::activations, part.name);
    }
    const auto check = [&](const TensorView& x, const TensorView& y, const TensorView& r) {
        return encoded(gpu, [&](runtime::CommandBuffer& commands) {
            conv.encode(commands, x, y, &r, scratch, 2);
        });
    };
    const TensorView x16 = runtime::view(input, DType::f16, {1, 7, 1, 4}, 8);
    const TensorView y16 = runtime::view(output, DType::f16, {1, 7, 1, 8}, 2);
    const TensorView r16 = runtime::view(residual, DType::f16, {1, 7, 1, 8}, 2);
    KINOMTL_EXPECT(check(x16, y16, r16) == "none",
                   "exact scratch admits half-vector input and scalar-aligned output/residual");
    auto plain_options = options;
    plain_options.pixel_norm.reset();
    const WinogradConv3d plain(gpu, kernels, weight, bias_view, plain_options,
                               "plain admission convolution");
    KINOMTL_EXPECT(
        encoded(gpu, [&](runtime::CommandBuffer& commands) { plain.prepare(commands); }) == "none",
        "a convolution without normalization prepares");
    const TensorView scalar_input = runtime::view(input, DType::f16, {1, 7, 1, 4}, 2);
    KINOMTL_EXPECT(encoded(gpu,
                           [&](runtime::CommandBuffer& commands) {
                               plain.encode(commands, scalar_input, y16, &r16, scratch, 2);
                           }) == "none",
                   "a convolution without normalization needs only scalar input alignment");
    for (const auto& part : parts) {
        scratch.*part.member =
            gpu.new_buffer(part.bytes - 1, Storage::gpu_only, Residency::activations, part.name);
        KINOMTL_EXPECT(check(x16, y16, r16) != "none",
                       std::string("one byte missing from ") + part.name + " scratch is refused");
        scratch.*part.member =
            gpu.new_buffer(part.bytes, Storage::gpu_only, Residency::activations, part.name);
    }
    for (const DType dtype : {DType::f16, DType::f32}) {
        const auto scalar = runtime::dtype_size(dtype);
        const TensorView x = runtime::view(input, dtype, {1, 7, 1, 4}, 4 * scalar);
        const TensorView y = runtime::view(output, dtype, {1, 7, 1, 8}, scalar);
        const TensorView r = runtime::view(residual, dtype, {1, 7, 1, 8}, scalar);
        KINOMTL_EXPECT(check(x, y, r) == "none", "valid minimum alignments are admitted");
        auto bad = x;
        ++bad.address;
        KINOMTL_EXPECT(check(bad, y, r) != "none", "a misaligned input scalar is refused");
        bad = x;
        bad.address += scalar;
        KINOMTL_EXPECT(check(bad, y, r).contains("vector alignment"),
                       "normalization refuses scalar-aligned input without vector alignment");
        bad = y;
        ++bad.address;
        KINOMTL_EXPECT(check(x, bad, r) != "none", "a misaligned output is refused");
        bad = r;
        ++bad.address;
        KINOMTL_EXPECT(check(x, y, bad) != "none", "a misaligned residual is refused");
    }

    const TensorView norm_output = runtime::view(output, DType::f16, {1, 7, 1, 4}, 8);
    const auto normalize = [&](const TensorView& x, const TensorView& y, std::int64_t first,
                               std::int64_t rows) {
        return encoded(gpu, [&](runtime::CommandBuffer& commands) {
            kernels::encode_pixel_norm_silu_rows(kernels, commands, x, first, rows, y, 1e-8f);
        });
    };
    for (const DType dtype : {DType::f16, DType::f32}) {
        const auto scalar = runtime::dtype_size(dtype);
        const TensorView x = runtime::view(input, dtype, {1, 7, 1, 4}, 4 * scalar);
        KINOMTL_EXPECT(normalize(x, norm_output, 0, 7) == "none",
                       "PixelNorm admits its minimum half4 or float4 input alignment");
        auto bad_input = x;
        bad_input.address += scalar;
        KINOMTL_EXPECT(normalize(bad_input, norm_output, 0, 7).contains("vector alignment"),
                       "PixelNorm itself refuses a scalar-aligned nonvector input");
    }
    const TensorView last_row = runtime::view(output, DType::f16, {1, 1, 1, 4}, 8);
    KINOMTL_EXPECT(normalize(x16, last_row, 6, 1) == "none",
                   "PixelNorm admits a row range ending exactly at the input height");
    auto bad = norm_output;
    bad.address += 2;
    KINOMTL_EXPECT(normalize(x16, bad, 0, 7).contains("vector alignment"),
                   "PixelNorm cannot store half4 vectors at merely half-aligned addresses");
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    KINOMTL_EXPECT(normalize(x16, norm_output, maximum, 2).contains("exceed height") &&
                       normalize(x16, norm_output, 1, maximum).contains("exceed height"),
                   "an overflowing first-row plus count is refused before forming the sum");
    KINOMTL_EXPECT(
        thrown([&] { conv.bands({maximum, 1, 1, 4}, 0); }).contains("padded Winograd") &&
            thrown([&] { conv.bands({1, 1, maximum, 4}, 0); }).contains("transformed row") &&
            thrown([&] { conv.bands({maximum / 2048 + 1, 1, 1, 4}, 0); }).contains("product row") &&
            thrown([&] {
                conv.bands({maximum / 4096 + 1, 12, 1, 4}, std::numeric_limits<std::size_t>::max());
            }).contains("product band") &&
            thrown([&] {
                conv.normalized_bytes({maximum, 7, 1, 4}, 2);
            }).contains("normalized Winograd"),
        "padded frames, scratch rows, complete bands and normalized bytes refuse overflow");
    KINOMTL_EXPECT(thrown([&] { conv.normalized_bytes(shape, 0); }) != "none",
                   "normalization requires at least one tile row");
    const auto coordinate = [&](std::int64_t height, std::int64_t width) {
        const std::array<std::int64_t, 4> input_shape{1, height, width, 4};
        const std::array<std::int64_t, 4> output_shape{1, height, width, 8};
        const TensorView x = TensorView::dense(DType::f16, input_shape, input.gpu_address(), {});
        const TensorView y = TensorView::dense(DType::f16, output_shape, output.gpu_address(), {});
        return check(x, y, y);
    };
    KINOMTL_EXPECT(
        coordinate(std::numeric_limits<std::int32_t>::max(), 1).contains("last transformed row") &&
            coordinate(1, std::numeric_limits<std::int32_t>::max())
                .contains("last transformed column"),
        "padded tile coordinates must fit the shader's signed coordinate arithmetic");
}

}  // namespace

int main() {
    return kinomtl::test::run("winograd", [] {
        check_size_arithmetic();
        runtime::Gpu gpu;
        const WinogradKernels kernels(gpu);
        const auto d2s = [](int t, int h, int w) {
            return ChannelPlacement::depth_to_space(t, h, w);
        };
        // 13 x 14 pixels: three tile rows and three tile columns, the last ones partial.
        check_conv(gpu, kernels,
                   {"plain, three bands",
                    {3, 13, 14, 32},
                    48,
                    ChannelPlacement::plain(),
                    false,
                    false,
                    0,
                    1,
                    DType::bf16,
                    1});
        check_conv(gpu, kernels,
                   {"PixelNorm by band, residual in place, three filter slabs",
                    {3, 13, 14, 32},
                    48,
                    ChannelPlacement::plain(),
                    true,
                    true,
                    16,
                    2,
                    DType::f16,
                    8});
        check_conv(gpu, kernels,
                   {"depth-to-space (2, 2, 2), first frame dropped",
                    {2, 7, 9, 16},
                    64,
                    d2s(2, 2, 2),
                    false,
                    false,
                    0,
                    0,
                    DType::bf16,
                    3});
        check_conv(gpu, kernels,
                   {"depth-to-space (2, 1, 1)",
                    {2, 7, 9, 16},
                    32,
                    d2s(2, 1, 1),
                    false,
                    false,
                    0,
                    0,
                    DType::bf16,
                    4});
        check_conv(gpu, kernels,
                   {"depth-to-space (1, 2, 2), transient slab",
                    {2, 7, 9, 16},
                    64,
                    d2s(1, 2, 2),
                    false,
                    false,
                    32,
                    0,
                    DType::bf16,
                    5});
        check_conv(gpu, kernels,
                   {"unpatchify by 4, PixelNorm by band, one-row bands",
                    {2, 13, 6, 16},
                    48,
                    ChannelPlacement::unpatchify(4),
                    true,
                    false,
                    0,
                    1,
                    DType::bf16,
                    9});
        check_conv(gpu, kernels,
                   {"one frame",
                    {1, 6, 6, 16},
                    16,
                    ChannelPlacement::plain(),
                    false,
                    false,
                    0,
                    0,
                    DType::bf16,
                    7});
        // The audio decoder's: 3x3 and causal along height, PixelNorm by band, a residual in
        // place, in two bands of two tile rows; and 3x3 over two frames, which must not mix.
        check_conv(gpu, kernels,
                   {"3x3 causal, PixelNorm by band, residual in place, two bands",
                    {1, 20, 16, 32},
                    48,
                    ChannelPlacement::plain(),
                    true,
                    true,
                    0,
                    2,
                    DType::f16,
                    10,
                    true,
                    true});
        check_conv(gpu, kernels,
                   {"3x3 on each of two frames",
                    {2, 7, 9, 16},
                    16,
                    ChannelPlacement::plain(),
                    false,
                    false,
                    0,
                    0,
                    DType::bf16,
                    11,
                    true,
                    false});
        // The audio encoder's: its first convolution's two input channels, a mel spectrogram's
        // stereo pair; and its stride-2 downsampling as the causal convolution's even rows and
        // odd columns, in two bands with PixelNorm by band and odd sides, so a wrong phase,
        // stride or rounding of the kept extent shows.
        check_conv(gpu, kernels,
                   {"3x3 causal, two input channels, two bands",
                    {1, 25, 13, 2},
                    32,
                    ChannelPlacement::plain(),
                    false,
                    false,
                    0,
                    2,
                    DType::bf16,
                    16,
                    true,
                    true});
        check_conv(gpu, kernels,
                   {"3x3 causal, even rows and odd columns, PixelNorm by band, two bands",
                    {1, 25, 13, 16},
                    24,
                    ChannelPlacement::subsample(2, 2, 0, 1),
                    true,
                    false,
                    0,
                    2,
                    DType::bf16,
                    17,
                    true,
                    true});
        check_conv(gpu, kernels,
                   {"3x3 causal, odd rows and even columns, residual in place",
                    {1, 14, 12, 16},
                    16,
                    ChannelPlacement::subsample(2, 2, 1, 0),
                    false,
                    true,
                    0,
                    0,
                    DType::f16,
                    18,
                    true,
                    true});
        // The spatial upscaler's: zeros in time, in two bands and over one frame, where the
        // decoder's padding would read that frame three times; and its upsampler.
        check_conv(gpu, kernels,
                   {"zeros in time, two bands",
                    {3, 13, 14, 32},
                    48,
                    ChannelPlacement::plain(),
                    false,
                    true,
                    0,
                    2,
                    DType::bf16,
                    13,
                    false,
                    false,
                    true});
        check_conv(gpu, kernels,
                   {"zeros in time, one frame",
                    {1, 6, 6, 16},
                    16,
                    ChannelPlacement::plain(),
                    false,
                    false,
                    0,
                    0,
                    DType::bf16,
                    14,
                    false,
                    false,
                    true});
        check_conv(gpu, kernels,
                   {"3x3 on each frame, depth-to-space (1, 2, 2)",
                    {2, 7, 9, 16},
                    64,
                    d2s(1, 2, 2),
                    false,
                    false,
                    0,
                    0,
                    DType::bf16,
                    15,
                    true,
                    false});
        // The video encoder's: causal in time over several frames, in bands; the first frame
        // taken once more before a downsampling that halves time, placed space to depth over the
        // frames with PixelNorm and a residual, in filter slabs; and one that halves space only.
        check_conv(gpu, kernels,
                   {"causal in time, three bands",
                    {5, 13, 14, 16},
                    24,
                    ChannelPlacement::plain(),
                    false,
                    false,
                    0,
                    1,
                    DType::bf16,
                    31,
                    false,
                    false,
                    false,
                    true,
                    false});
        check_conv(gpu, kernels,
                   {"causal, the first frame repeated, space-to-depth (2, 2, 2) over frames",
                    {5, 12, 12, 16},
                    4,
                    ChannelPlacement::space_to_depth(2, 2, 2),
                    true,
                    true,
                    2,
                    1,
                    DType::bf16,
                    37,
                    false,
                    false,
                    false,
                    true,
                    true});
        check_conv(gpu, kernels,
                   {"causal, space-to-depth (1, 2, 2) over frames",
                    {3, 12, 12, 16},
                    8,
                    ChannelPlacement::space_to_depth(1, 2, 2),
                    false,
                    false,
                    0,
                    0,
                    DType::f16,
                    41,
                    false,
                    false,
                    false,
                    true,
                    false});
        check_pixel_norm_silu(gpu, kernels, 16, 26);
        check_pixel_norm_silu(gpu, kernels, 1024, 27);
        check_pixel_norm_silu_rows(gpu, kernels, 28);
        check_admission(gpu, kernels);
    });
}
