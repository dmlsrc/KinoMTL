#include "engine/models/ltx2/kernels/vocoder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/models/ltx2/kernels/vocoder.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::groups;
using kernels::u32;
using runtime::Signal;
namespace vk = vocoder;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::TensorView;

constexpr std::int64_t kU32 = std::numeric_limits<std::uint32_t>::max();

constexpr Require require("vocoder kernels: ");

bool is_signal_type(DType dtype) { return dtype == DType::f32 || dtype == DType::f16; }

}  // namespace

VocoderKernels::VocoderKernels(runtime::Gpu& gpu) {
    const runtime::PipelineRequest requests[] = {
        {&snake_f32_f32, "kinomtl_vocoder_snake_f32_f32"},
        {&snake_f32_f16, "kinomtl_vocoder_snake_f32_f16"},
        {&snake_f16_f16, "kinomtl_vocoder_snake_f16_f16"},
        {&snake_f16_f32, "kinomtl_vocoder_snake_f16_f32"},
        {&magnitude, "kinomtl_vocoder_magnitude"},
        {&deinterleave, "kinomtl_vocoder_deinterleave"},
        {&finish_f32, "kinomtl_vocoder_finish_f32"},
        {&finish_f16, "kinomtl_vocoder_finish_f16"},
    };
    gpu.library("ltx2_vocoder").build(requests);
}

const runtime::Pipeline& VocoderKernels::snake(DType in, DType out) const {
    require(is_signal_type(in) && is_signal_type(out),
            "the activation reads and writes F32 or F16");
    if (in == DType::f32) {
        return out == DType::f32 ? snake_f32_f32 : snake_f32_f16;
    }
    return out == DType::f32 ? snake_f16_f32 : snake_f16_f16;
}

std::array<float, 43> skip_resampler_taps() {
    // Ratio 3 with a Hann window: rolloff 0.99, width ceil(6 / 0.99) = 7, 2 * 7 * 3 + 1 taps,
    // computed in double and rounded to float.
    constexpr double kRolloff = 0.99;
    constexpr int kRatio = 3;
    constexpr int kWidth = 7;
    std::array<float, 43> taps{};
    for (int index = 0; index < 43; ++index) {
        const double position = (static_cast<double>(index) / kRatio - kWidth) * kRolloff;
        const double bounded = std::clamp(position, -6.0, 6.0);
        const double window = std::pow(std::cos(bounded * std::numbers::pi / 12.0), 2.0);
        const double sinc =
            position == 0.0 ? 1.0
                            : std::sin(std::numbers::pi * position) / (std::numbers::pi * position);
        taps[static_cast<std::size_t>(index)] =
            static_cast<float>(sinc * window * kRolloff / kRatio);
    }
    return taps;
}

void encode_snake(const VocoderKernels& kernels, CommandBuffer& commands, const Signal& input,
                  const Signal& output, const SnakeParameters& parameters) {
    require(input.address != 0 && output.address != 0 && input.address != output.address,
            "the activation needs an input and an output apart from it");
    require(input.length == output.length && input.channels == output.channels &&
                input.length > 0 && input.channels > 0,
            "the activation's output " + output.describe() + " must match its input " +
                input.describe());
    require(
        parameters.up != 0 && parameters.down != 0 && parameters.alpha != 0 && parameters.beta != 0,
        "the activation's parameters are missing");
    const auto& pipeline = kernels.snake(input.dtype, output.dtype);
    const auto input_alignment = input.dtype == DType::f32 ? 4u : 2u;
    const auto output_alignment = output.dtype == DType::f32 ? 4u : 2u;
    if (input.address % input_alignment != 0 || output.address % output_alignment != 0 ||
        parameters.up % 4 != 0 || parameters.down % 4 != 0 || parameters.alpha % 4 != 0 ||
        parameters.beta % 4 != 0) {
        throw Error("vocoder kernels: the activation and its parameters need scalar alignment");
    }
    // The kernel indexes rows in 32 bits, and its upsampled positions in int.
    const auto elements =
        kernels::checked_product({input.length, input.channels}, "snake input elements");
    constexpr std::int64_t max_rows =
        (std::int64_t{std::numeric_limits<std::int32_t>::max()} - 1 - 2 * vk::kSnakeTaps) / 2;
    require(elements <= kU32 && input.length <= max_rows,
            "a signal of " + input.describe() + " exceeds the activation's 32-bit indexing");
    // Threads along channels first, so a simdgroup's lanes take neighboring channels of a row.
    const auto lanes = static_cast<std::uint32_t>(std::min<std::int64_t>(input.channels, 32));
    const std::uint32_t runs_per_group = 256u / lanes;
    const std::int64_t runs = input.length / vk::kSnakeRun + (input.length % vk::kSnakeRun != 0);
    const vk::SnakeParams params{u32(input.channels, "channels"), u32(input.length, "rows")};
    commands.barrier();
    commands.bind(vk::kSnakeInput, input.address);
    commands.bind(vk::kSnakeUp, parameters.up);
    commands.bind(vk::kSnakeDown, parameters.down);
    commands.bind(vk::kSnakeAlpha, parameters.alpha);
    commands.bind(vk::kSnakeBeta, parameters.beta);
    commands.bind(vk::kSnakeOutput, output.address);
    commands.bind_constant(vk::kSnakeParams, params);
    commands.dispatch(pipeline, {groups(input.channels, lanes), groups(runs, runs_per_group), 1},
                      {lanes, runs_per_group, 1});
}

void encode_magnitude(const VocoderKernels& kernels, CommandBuffer& commands,
                      const TensorView& spectrum, const TensorView& output) {
    require(spectrum.dtype == DType::f32 && spectrum.rank == 2 && spectrum.is_dense() &&
                spectrum.dim(1) % 2 == 0 && output.dtype == DType::f32 && output.rank == 2 &&
                output.is_dense() && output.dim(0) == spectrum.dim(0) &&
                output.dim(1) == spectrum.dim(1) / 2,
            "the magnitude takes F32 [rows, 2 bins] into F32 [rows, bins], not " +
                spectrum.describe() + " into " + output.describe());
    if (spectrum.address % 4 != 0 || output.address % 4 != 0) {
        throw Error("vocoder kernels: the magnitude needs 4-byte scalar alignment");
    }
    require(
        kernels::checked_product({spectrum.dim(0), spectrum.dim(1)}, "spectrum elements") <= kU32,
        "a spectrum of " + spectrum.describe() + " exceeds the kernel's 32-bit indexing");
    const vk::MagnitudeParams params{u32(output.dim(0), "rows"), u32(output.dim(1), "bins")};
    commands.barrier();
    commands.bind(vk::kMagnitudeSpectrum, spectrum.address);
    commands.bind(vk::kMagnitudeOutput, output.address);
    commands.bind_constant(vk::kMagnitudeParams, params);
    commands.dispatch(kernels.magnitude, {groups(params.bins, 64), params.rows, 1}, {64, 1, 1});
}

void encode_deinterleave(const VocoderKernels& kernels, CommandBuffer& commands,
                         const Signal& input, std::uint64_t output, std::int64_t channel_stride) {
    require(input.dtype == DType::f32 && input.address != 0 && output != 0 && input.length >= 0 &&
                input.channels > 0,
            "deinterleaving takes an F32 signal, not " + input.describe());
    if (input.address % 4 != 0 || output % 4 != 0) {
        throw Error("vocoder kernels: deinterleaving needs 4-byte scalar alignment");
    }
    require(channel_stride >= input.length &&
                kernels::checked_product({channel_stride, input.channels},
                                         "deinterleaved elements") <= kU32,
            "deinterleaved channels must not overlap and must stay in 32-bit range");
    const vk::DeinterleaveParams params{u32(input.length, "samples"),
                                        u32(input.channels, "channels"),
                                        u32(channel_stride, "the channel stride")};
    commands.barrier();
    commands.bind(vk::kDeinterleaveInput, input.address);
    commands.bind(vk::kDeinterleaveOutput, output);
    commands.bind_constant(vk::kDeinterleaveParams, params);
    commands.dispatch(kernels.deinterleave, {groups(params.length, 256), params.channels, 1},
                      {256, 1, 1});
}

void encode_finish(const VocoderKernels& kernels, CommandBuffer& commands, std::uint64_t base,
                   std::int64_t base_length, std::int64_t base_stride, std::uint64_t filter,
                   const Signal& residual, const TensorView& output) {
    require(base != 0 && filter != 0 && base_length > 0 && base_stride >= base_length,
            "the final mix needs the base waveform's channels and the resampler's taps");
    const auto residual_length =
        kernels::checked_product({vk::kSkipRatio, base_length}, "final mix residual length");
    require(is_signal_type(residual.dtype) && residual.channels > 0 &&
                residual.length == residual_length,
            "the residual must be F32 or F16 with 3 times the base's " +
                std::to_string(base_length) + " samples, not " + residual.describe());
    require(output.dtype == DType::f32 && output.rank == 2 && output.is_dense() &&
                output.dim(1) == residual.channels && output.dim(0) <= residual.length &&
                output.dim(0) > 0,
            "the waveform must be dense F32 [at most " + std::to_string(residual.length) + ", " +
                std::to_string(residual.channels) + "], not " + output.describe());
    const auto residual_alignment = residual.dtype == DType::f32 ? 4u : 2u;
    if (base % 4 != 0 || filter % 4 != 0 || residual.address % residual_alignment != 0 ||
        output.address % 4 != 0) {
        throw Error("vocoder kernels: the final mix needs scalar alignment");
    }
    require(kernels::checked_product({residual.length, residual.channels},
                                     "final mix residual elements") <= kU32 &&
                kernels::checked_product({base_stride, residual.channels},
                                         "final mix base elements") <= kU32,
            "the final mix exceeds the kernel's 32-bit indexing");
    const vk::FinishParams params{
        u32(base_length, "base samples"), u32(base_stride, "the base's stride"),
        u32(residual.channels, "channels"), u32(output.dim(0), "samples")};
    commands.barrier();
    commands.bind(vk::kFinishBase, base);
    commands.bind(vk::kFinishFilter, filter);
    commands.bind(vk::kFinishResidual, residual.address);
    commands.bind(vk::kFinishOutput, output.address);
    commands.bind_constant(vk::kFinishParams, params);
    commands.dispatch(residual.dtype == DType::f32 ? kernels.finish_f32 : kernels.finish_f16,
                      {groups(params.samples, 256), params.channels, 1}, {256, 1, 1});
}

}  // namespace kinomtl::ltx2
