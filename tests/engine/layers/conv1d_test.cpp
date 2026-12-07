// The 1D convolutions (layers/conv1d.hpp) on the GPU against CPU loops in double: Conv1d with
// every epilogue the vocoder uses (bias, one or two residuals with one of them the output itself, a
// factor, a clamp, which passes a sum that is not finite unchanged), dilated, permuted, 1x1, in
// FP32 and in FP16 with FP32 sums; and ConvTranspose1d at the vocoder's three geometries. Every
// shape leaves partial tiles in rows, columns and depth. Nothing writes an output's guard rows.
// A layer builds a call's pipeline ahead of its encode, and two layers whose calls have the same
// types, bias and epilogue share one, whatever their widths, which their products read at run
// time.
#include "engine/layers/conv1d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <print>
#include <string>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/engine/kernels/product_signals.hpp"
#include "tests/engine/layers/conv1d_reference.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using namespace kinomtl::test;
using kernels::ProductKernels;
using layers::Conv1d;
using layers::ConvTranspose1d;
using layers::LayerOutput;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using runtime::TensorView;

struct Conv1dCase {
    const char* name;
    std::int64_t length;
    std::int64_t in;
    std::int64_t out;
    std::int64_t k;
    int dilation;
    bool bias;
    int residuals;  // 1: the output in place; 2: also a second signal
    std::optional<float> scale;
    bool clip;
    DType in_dtype;
    DType weight_dtype;
    DType out_dtype;
    bool permute;
    std::uint64_t seed;
};

void check_conv1d(runtime::Gpu& gpu, const ProductKernels& kernels, const Conv1dCase& c) {
    const Weight weight =
        make_weight(gpu, static_cast<std::size_t>(c.out * c.in * c.k),
                    static_cast<float>(1.0 / std::sqrt(static_cast<double>(c.k * c.in))),
                    c.weight_dtype, c.seed);
    const test::Stored bias =
        test::normal_values(static_cast<std::size_t>(c.out), 0.1f, DType::bf16, c.seed + 1);
    Buffer bias_buffer = test::upload(gpu, bias.bits, "bias", Residency::weights);
    const TensorView weight_view = runtime::view(weight.buffer, DType::bf16, {c.out, c.in, c.k});
    const TensorView bias_view = runtime::view(bias_buffer, DType::bf16, {c.out});
    Conv1d::Options options;
    options.dilation = c.dilation;
    options.weight_dtype = c.weight_dtype;
    if (c.permute) {
        // As the base vocoder's first layer reads the audio decoder's [T][64][2] mel: column
        // m * 2 + ch holds the weight's channel ch * (in / 2) + m.
        for (std::int64_t column = 0; column < c.in; ++column) {
            options.input_order.push_back(
                static_cast<std::uint32_t>((column % 2) * (c.in / 2) + column / 2));
        }
    }
    const Conv1d conv(gpu, kernels, weight_view, c.bias ? &bias_view : nullptr, options, c.name);
    const std::int64_t guard = conv.reach() + 3;
    HostSignal input = make_signal(gpu, c.in_dtype, c.length, c.in, guard, 1.0f, c.seed + 2);
    HostSignal output = make_signal(gpu, c.out_dtype, c.length, c.out, 2, 1.0f, 0, true);
    HostSignal second;
    if (c.residuals >= 1) {
        fill_rows(output, 1.0f, c.seed + 3);
    }
    if (c.residuals >= 2) {
        second = make_signal(gpu, c.out_dtype, c.length, c.out, 2, 1.0f, c.seed + 4);
    }
    const std::vector<double> residual = output.values;

    runtime::CommandBuffer prep = gpu.begin("prepare conv1d weights");
    conv.prepare(prep);
    gpu.commit(prep);
    runtime::CommandBuffer commands = gpu.begin(c.name);
    LayerOutput out{output.signal, c.residuals >= 1 ? &output.signal : nullptr,
                    c.residuals >= 2 ? &second.signal : nullptr, c.scale, c.clip};
    conv.encode(kernels, commands, input.signal, out);
    gpu.wait(gpu.commit(commands));

    test::Exact exact =
        test::conv1d_exact(input.values, c.length, c.in, weight.read, c.out, c.k, c.dilation,
                           c.bias ? &bias.values : nullptr, options.input_order);
    for (std::size_t index = 0; index < exact.value.size(); ++index) {
        double value = exact.value[index];
        double magnitude = exact.magnitude[index];
        if (c.residuals >= 1) {
            value += residual[index];
            magnitude += std::fabs(residual[index]);
        }
        if (c.residuals >= 2) {
            value += second.values[index];
            magnitude += std::fabs(second.values[index]);
        }
        if (c.scale) {
            value *= *c.scale;
            magnitude *= std::fabs(*c.scale);
        }
        if (c.clip) {
            value = std::clamp(value, -1.0, 1.0);
        }
        exact.value[index] = value;
        exact.magnitude[index] = magnitude;
    }
    expect_close(c.name, output.signal, output.buffer, exact.value, exact.magnitude);
}

// The clamp passes a sum that is not finite unchanged, for the finite checks after the layers
// that use it: input rows 20, 50 and 80 hold an infinity, a NaN and a negative infinity, and the
// sums of the 7 output rows each reaches are not finite, NaN or the same infinity as the exact
// sum; every finite sum is clamped as before.
void check_clip_not_finite(runtime::Gpu& gpu, const ProductKernels& kernels) {
    constexpr std::int64_t kLength = 100, kIn = 24, kOut = 8, kTaps = 7;
    const std::string name = "conv1d k 7, clamp, values that are not finite, F32";
    const Weight weight = make_weight(
        gpu, static_cast<std::size_t>(kOut * kIn * kTaps),
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(kTaps * kIn))), DType::f32, 10);
    const TensorView weight_view = runtime::view(weight.buffer, DType::bf16, {kOut, kIn, kTaps});
    Conv1d::Options options;
    options.weight_dtype = DType::f32;
    const Conv1d conv(gpu, kernels, weight_view, nullptr, options, name);
    HostSignal input = make_signal(gpu, DType::f32, kLength, kIn, conv.reach() + 3, 2.0f, 11);
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    const std::array<std::pair<std::int64_t, double>, 3> injected{
        {{20 * kIn + 1, kInfinity},
         {50 * kIn + 9, std::numeric_limits<double>::quiet_NaN()},
         {80 * kIn + 17, -kInfinity}}};
    for (const auto& [index, value] : injected) {
        input.signal.host.store<float>(static_cast<std::size_t>(index), static_cast<float>(value));
        input.values[static_cast<std::size_t>(index)] = value;
    }
    HostSignal output = make_signal(gpu, DType::f32, kLength, kOut, 2, 1.0f, 0, true);
    runtime::CommandBuffer prep = gpu.begin("prepare conv1d weights");
    conv.prepare(prep);
    gpu.commit(prep);
    runtime::CommandBuffer commands = gpu.begin(name);
    conv.encode(kernels, commands, input.signal,
                LayerOutput{output.signal, nullptr, nullptr, std::nullopt, true});
    gpu.wait(gpu.commit(commands));

    const test::Exact exact = test::conv1d_exact(input.values, kLength, kIn, weight.read, kOut,
                                                 kTaps, 1, nullptr, options.input_order);
    std::size_t not_finite = 0, clipped = 0;
    bool agrees = true;
    for (std::size_t index = 0; index < exact.value.size(); ++index) {
        const double sum = exact.value[index];
        const double value = read_row_value(output.signal, index);
        if (std::isnan(sum)) {
            agrees = agrees && std::isnan(value);
            ++not_finite;
        } else if (std::isinf(sum)) {
            agrees = agrees && value == sum;
            ++not_finite;
        } else {
            const double clamped = std::clamp(sum, -1.0, 1.0);
            clipped += clamped != sum ? 1 : 0;
            agrees =
                agrees && std::fabs(value - clamped) <=
                              kSumTolerance * exact.magnitude[index] + 0x1p-23 * std::fabs(clamped);
        }
    }
    std::print("{}: {:d} sums not finite, {:d} clipped\n", name, not_finite, clipped);
    KINOMTL_EXPECT(agrees, name +
                               ": an output is not its clamped sum, or is finite where the "
                               "sum is not");
    KINOMTL_EXPECT(not_finite == 3 * kTaps * kOut && clipped > 0,
                   name + ": the sums that are not finite are not the 168 the rows reach");
    KINOMTL_EXPECT(guards_untouched(output.signal, output.buffer.bytes()),
                   name + ": a guard row of the output was written");
}

struct TransposeCase {
    const char* name;
    std::int64_t length;
    std::int64_t in;
    std::int64_t out;
    std::int64_t k;
    int stride;
    int padding;
    DType in_dtype;
    DType weight_dtype;
    DType out_dtype;
    std::uint64_t seed;
};

void check_transpose(runtime::Gpu& gpu, const ProductKernels& kernels, const TransposeCase& c) {
    const Weight weight = make_weight(
        gpu, static_cast<std::size_t>(c.in * c.out * c.k),
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(c.in))), c.weight_dtype, c.seed);
    const test::Stored bias =
        test::normal_values(static_cast<std::size_t>(c.out), 0.1f, DType::bf16, c.seed + 1);
    Buffer bias_buffer = test::upload(gpu, bias.bits, "bias", Residency::weights);
    const TensorView weight_view = runtime::view(weight.buffer, DType::bf16, {c.in, c.out, c.k});
    const TensorView bias_view = runtime::view(bias_buffer, DType::bf16, {c.out});
    const ConvTranspose1d conv(gpu, kernels, weight_view, &bias_view, c.stride, c.padding,
                               c.weight_dtype, c.name);
    HostSignal input =
        make_signal(gpu, c.in_dtype, c.length, c.in, conv.reach() + 1, 1.0f, c.seed + 2);
    HostSignal output = make_signal(gpu, c.out_dtype, c.length * c.stride, c.out, 2, 1.0f, 0, true);
    runtime::CommandBuffer prep = gpu.begin("prepare transposed weights");
    conv.prepare(prep);
    gpu.commit(prep);
    runtime::CommandBuffer commands = gpu.begin(c.name);
    LayerOutput out;
    out.output = output.signal;
    conv.encode(kernels, commands, input.signal, out);
    gpu.wait(gpu.commit(commands));
    const test::Exact exact = test::conv_transpose1d_exact(
        input.values, c.length, c.in, weight.read, c.out, c.k, c.stride, c.padding, &bias.values);
    KINOMTL_EXPECT(static_cast<std::int64_t>(exact.value.size()) == c.length * c.stride * c.out,
                   std::string(c.name) + ": PyTorch's output length is not stride rows per row");
    expect_close(c.name, output.signal, output.buffer, exact.value, exact.magnitude);
}

}  // namespace

namespace {

void check_build_for(runtime::Gpu& gpu, const ProductKernels& kernels) {
    const Weight small = make_weight(gpu, 40 * 24 * 7, 0.1f, DType::f32, 12);
    const Weight wide = make_weight(gpu, 64 * 48 * 3, 0.1f, DType::f32, 13);
    const Weight bias = make_weight(gpu, 64, 0.1f, DType::f32, 14);
    const TensorView small_bias = runtime::view(bias.buffer, DType::bf16, {40});
    const TensorView wide_bias = runtime::view(bias.buffer, DType::bf16, {64});
    Conv1d::Options options;
    options.weight_dtype = DType::f32;
    Conv1d::Options dilated = options;
    dilated.dilation = 3;
    const Conv1d first(gpu, kernels, runtime::view(small.buffer, DType::bf16, {40, 24, 7}),
                       &small_bias, options, "first");
    const Conv1d second(gpu, kernels, runtime::view(wide.buffer, DType::bf16, {64, 48, 3}),
                        &wide_bias, dilated, "second");
    Signal rows;
    rows.dtype = DType::f32;
    LayerOutput plain;
    plain.output = rows;
    LayerOutput accumulated = plain;
    accumulated.residual = &rows;
    const runtime::Pipeline& a = first.build_for(kernels, DType::f32, plain);
    KINOMTL_EXPECT(a.valid() && &second.build_for(kernels, DType::f32, plain) == &a,
                   "two layers of one kind of call share a pipeline, whatever their widths");
    KINOMTL_EXPECT(&first.build_for(kernels, DType::f32, accumulated) != &a &&
                       &first.build_for(kernels, DType::f16, plain) != &a,
                   "and another epilogue or input type has its own");
}

}  // namespace

int main() {
    return kinomtl::test::run("conv1d", [] {
        runtime::Gpu gpu;
        const ProductKernels kernels(gpu);
        using D = DType;
        // Rows 100 or 200: partial row tiles; columns 40 or 48 and depths 24 or 48: partial column
        // tiles and depth below or between MPP's steps.
        check_conv1d(gpu, kernels,
                     {"conv1d k 7, bias, F32", 100, 24, 40, 7, 1, true, 0, std::nullopt, false,
                      D::f32, D::f32, D::f32, false, 1});
        check_conv1d(
            gpu, kernels,
            {"conv1d k 11 dilation 5, bias, residual in place and a second, scale 1/3, "
             "F16 operands into F32",
             200, 48, 48, 11, 5, true, 2, 1.0f / 3.0f, false, D::f16, D::f16, D::f32, false, 2});
        check_conv1d(gpu, kernels,
                     {"conv1d k 3 dilation 3, bias, clamp, F16 into F16", 100, 48, 40, 3, 3, true,
                      0, std::nullopt, true, D::f16, D::f16, D::f16, false, 3});
        check_clip_not_finite(gpu, kernels);
        check_conv1d(gpu, kernels,
                     {"conv1d k 7, permuted input, F16 input by F32 weights", 100, 32, 40, 7, 1,
                      true, 0, std::nullopt, false, D::f16, D::f32, D::f32, true, 4});
        check_conv1d(gpu, kernels,
                     {"conv1d k 1, residual in place, F32 input by F16 weights", 100, 48, 40, 1, 1,
                      true, 1, std::nullopt, false, D::f32, D::f16, D::f32, false, 5});
        check_conv1d(gpu, kernels,
                     {"conv1d k 7, bias, F32 input by F16 weights into F16", 100, 32, 40, 7, 1,
                      true, 0, std::nullopt, false, D::f32, D::f16, D::f16, false, 9});
        check_transpose(gpu, kernels,
                        {"transposed k 11 stride 5 padding 3, F32", 37, 32, 16, 11, 5, 3, D::f32,
                         D::f32, D::f32, 6});
        check_transpose(gpu, kernels,
                        {"transposed k 4 stride 2 padding 1, F16 operands into F32", 45, 48, 24, 4,
                         2, 1, D::f16, D::f16, D::f32, 7});
        check_transpose(gpu, kernels,
                        {"transposed k 12 stride 6 padding 3, F32", 23, 24, 40, 12, 6, 3, D::f32,
                         D::f32, D::f32, 8});
        check_build_for(gpu, kernels);
    });
}
