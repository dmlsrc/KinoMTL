#include "engine/kernels/group_norm.hpp"

#include <bit>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/group_norm.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

using runtime::DType;
using runtime::TensorView;

// Pixels each threadgroup of the statistics passes sums.
constexpr std::int64_t kChunkPixels = 32;

constexpr Require require("group_norm: ");

std::int64_t chunks_of(std::int64_t pixels) {
    require(pixels >= 0, "a pixel count cannot be negative");
    return pixels / kChunkPixels + (pixels % kChunkPixels != 0);
}

}  // namespace

GroupNormKernels::GroupNormKernels(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("group_norm");
    partials_ = library.pipeline("group_norm_partials");
    finalize_ = library.pipeline("group_norm_finalize");
    apply_ = library.pipeline("group_norm_apply");
}

std::size_t GroupNormKernels::partials_bytes(std::int64_t pixels, int groups) {
    require(groups > 0, "a group count must be positive");
    return static_cast<std::size_t>(
        checked_product({chunks_of(pixels), groups, sizeof(float)}, "group_norm partial bytes"));
}

std::size_t GroupNormKernels::statistics_bytes(int groups) {
    require(groups > 0, "a group count must be positive");
    return static_cast<std::size_t>(
        checked_product({2, groups, sizeof(float)}, "group_norm statistics bytes"));
}

void GroupNormKernels::encode(runtime::CommandBuffer& commands, const TensorView& input, int groups,
                              const TensorView& gamma, const TensorView& beta, float eps,
                              const TensorView* residual, bool silu, const TensorView& output,
                              const GroupNormScratch& scratch) const {
    require(input.dtype == DType::f16 && input.rank >= 2 && input.is_dense() && input.numel() > 0,
            "the input must be dense F16 [..., channels], not " + input.describe());
    const std::int64_t channels = input.dim(-1);
    const std::int64_t pixels = input.numel() / channels;
    require(groups > 0 && channels % groups == 0, std::to_string(channels) +
                                                      " channels do not split into " +
                                                      std::to_string(groups) + " groups");
    const std::int64_t group_channels = channels / groups;
    const std::int64_t group_threads = group_channels / 4;
    require(group_channels % 4 == 0 &&
                std::has_single_bit(static_cast<std::uint64_t>(group_threads)) &&
                group_threads <= 32 && channels / 4 <= partials_.max_threads_per_threadgroup(),
            "groups of " + std::to_string(group_channels) + " channels out of " +
                std::to_string(channels) + " do not fit the reduction's simdgroups");
    require(input.numel() < (std::int64_t{1} << 31),
            input.describe() + " has more elements than the kernels' 32-bit indexing reaches");
    for (const TensorView* affine : {&gamma, &beta}) {
        require(affine->dtype == DType::f32 && affine->is_dense() && affine->numel() == channels,
                "gamma and beta must be dense F32 [" + std::to_string(channels) + "], not " +
                    affine->describe());
    }
    require(output.dtype == DType::f16 && output.is_dense() && output.same_shape(input),
            "the output must be dense F16 " + input.describe() + ", not " + output.describe());
    if (residual != nullptr) {
        require(
            residual->dtype == DType::f16 && residual->is_dense() && residual->same_shape(input),
            "the residual must be dense F16 " + input.describe() + ", not " + residual->describe());
    }
    require(input.address % 8 == 0 && output.address % 8 == 0 &&
                (residual == nullptr || residual->address % 8 == 0) && gamma.address % 16 == 0 &&
                beta.address % 16 == 0,
            "F16 streams need 8-byte alignment and F32 affine values need 16-byte alignment");
    const std::int64_t chunks = chunks_of(pixels);
    require(scratch.partials.valid() && scratch.partials.size() >= partials_bytes(pixels, groups) &&
                scratch.statistics.valid() && scratch.statistics.size() >= statistics_bytes(groups),
            "the scratch is smaller than " + std::to_string(pixels) + " pixels in " +
                std::to_string(groups) + " groups need");

    // Two passes, each summing chunks then their partials: the means, then the variances about
    // them.
    for (std::uint32_t pass = 0; pass < 2; ++pass) {
        commands.bind(group_norm::kPartialsInput, input.address);
        commands.bind(group_norm::kPartialsStatistics, scratch.statistics.gpu_address());
        commands.bind(group_norm::kPartialsOutput, scratch.partials.gpu_address());
        commands.bind_constant(
            group_norm::kPartialsParams,
            group_norm::PartialsParams{static_cast<std::uint32_t>(pixels),
                                       static_cast<std::uint32_t>(channels),
                                       static_cast<std::uint32_t>(groups),
                                       static_cast<std::uint32_t>(kChunkPixels), pass});
        commands.barrier();
        commands.dispatch(partials_, {static_cast<std::uint32_t>(chunks), 1, 1},
                          {static_cast<std::uint32_t>(channels / 4), 1, 1});
        commands.bind(group_norm::kFinalizePartials, scratch.partials.gpu_address());
        commands.bind(group_norm::kFinalizeStatistics, scratch.statistics.gpu_address());
        commands.bind_constant(
            group_norm::kFinalizeParams,
            group_norm::FinalizeParams{static_cast<std::uint32_t>(chunks),
                                       static_cast<std::uint32_t>(groups),
                                       static_cast<float>(pixels * group_channels), eps, pass});
        commands.barrier();
        commands.dispatch(finalize_, {1, 1, 1}, {static_cast<std::uint32_t>(groups), 1, 1});
    }

    commands.bind(group_norm::kApplyInput, input.address);
    commands.bind(group_norm::kApplyStatistics, scratch.statistics.gpu_address());
    commands.bind(group_norm::kApplyGamma, gamma.address);
    commands.bind(group_norm::kApplyBeta, beta.address);
    // The residual flag disables this read, but the slot still needs a live address.
    commands.bind(group_norm::kApplyResidual,
                  residual != nullptr ? residual->address : output.address);
    commands.bind(group_norm::kApplyOutput, output.address);
    commands.bind_constant(group_norm::kApplyParams,
                           group_norm::ApplyParams{static_cast<std::uint32_t>(pixels),
                                                   static_cast<std::uint32_t>(channels),
                                                   static_cast<std::uint32_t>(group_channels),
                                                   residual != nullptr ? 1u : 0u, silu ? 1u : 0u});
    commands.barrier();
    // 256-thread groups: up to 256 of a pixel's channel vectors, by as many pixels as fill them.
    const auto vectors = static_cast<std::uint32_t>(channels / 4);
    const std::uint32_t width = vectors < 256 ? vectors : 256;
    const std::uint32_t rows = 256 / width;
    commands.dispatch(apply_, {kernels::groups(vectors, width), kernels::groups(pixels, rows), 1},
                      {width, rows, 1});
}

}  // namespace kinomtl::kernels
