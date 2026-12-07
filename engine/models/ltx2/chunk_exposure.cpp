#include "engine/models/ltx2/chunk_exposure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::DType;
using runtime::TensorView;

constexpr Require require("LTX chunk exposure: ");

// Rows `first` to `first + count - 1` of `latent`, dense F16 [tokens, channels].
TensorView rows(const TensorView& latent, std::int64_t first, std::int64_t count) {
    const std::array<std::int64_t, 2> shape{count, latent.dim(1)};
    return TensorView::dense(DType::f16, shape,
                             latent.address + static_cast<std::uint64_t>(first * latent.dim(1) * 2),
                             {});
}

bool is_rows(const TensorView& view, std::int64_t channels) {
    return view.dtype == DType::f16 && view.rank == 2 && view.is_dense() && view.dim(0) > 0 &&
           view.dim(1) == channels;
}

}  // namespace

ExposureKeeper::ExposureKeeper(runtime::Gpu& gpu, std::int64_t channels)
    : gpu_(gpu), channels_(channels), adain_(gpu), seam_(gpu) {
    require(adain_channels(channels), "a latent of " + std::to_string(channels) +
                                          " channels, which the mean kernels do not take");
}

std::vector<double> ExposureKeeper::keep(const TensorView& output, const TensorView& start,
                                         const TensorView& held_output, std::int64_t frame_tokens,
                                         std::int64_t held_frames) {
    require(
        is_rows(output, channels_) && is_rows(start, channels_) && is_rows(held_output, channels_),
        "the latents must be dense F16 [tokens, " + std::to_string(channels_) + "], not " +
            output.describe() + ", " + start.describe() + " and " + held_output.describe());
    require(frame_tokens > 0 && output.dim(0) % frame_tokens == 0 && start.dim(0) == output.dim(0),
            "the chunk's output and start must be the same whole latent frames of " +
                std::to_string(frame_tokens) + " tokens, not " + output.describe() + " and " +
                start.describe());
    const std::int64_t frames = output.dim(0) / frame_tokens;
    require(held_frames >= 1 && held_frames < frames &&
                held_output.dim(0) == held_frames * frame_tokens,
            "a chunk of " + std::to_string(frames) + " latent frames carries in at least one and " +
                "has one of its own, and the previous chunk's output holds those it carries in, " +
                "not " + std::to_string(held_frames) + " in " + held_output.describe());
    const std::int64_t made = frames - held_frames;
    // Each slot's statistics, F32 [2, channels], its row 1 the means: the previous chunk's output
    // and this chunk's start over the carried frames, then each new frame's start and output.
    const std::int64_t slots = 2 + 2 * made;
    const std::int64_t slot_bytes = 2 * channels_ * 4;
    runtime::Buffer statistics =
        gpu_.new_buffer(static_cast<std::size_t>(slots * slot_bytes), runtime::Storage::shared,
                        runtime::Residency::activations, "chunk exposure means");
    const std::int64_t most = held_frames * frame_tokens;
    runtime::Buffer partials = gpu_.new_buffer(
        static_cast<std::size_t>(adain_partial_rows(std::max(most, frame_tokens), channels_) *
                                 channels_ * 4),
        runtime::Storage::shared, runtime::Residency::activations, "chunk exposure partials");
    // The partial sums' scratch for means over `tokens` tokens, as the mean kernels size it.
    const auto scratch = [&](std::int64_t tokens) {
        const std::array<std::int64_t, 2> shape{adain_partial_rows(tokens, channels_), channels_};
        return TensorView::dense(DType::f32, shape, partials.gpu_address(), {});
    };
    const auto slot = [&](std::int64_t index) {
        const std::array<std::int64_t, 2> shape{2, channels_};
        return TensorView::dense(
            DType::f32, shape,
            statistics.gpu_address() + static_cast<std::uint64_t>(index * slot_bytes), {});
    };
    const auto means = [&](std::int64_t index) {
        const std::array<std::int64_t, 1> shape{channels_};
        return TensorView::dense(DType::f32, shape,
                                 statistics.gpu_address() +
                                     static_cast<std::uint64_t>(index * slot_bytes + channels_ * 4),
                                 {});
    };
    runtime::CommandBuffer commands = gpu_.begin("chunk exposure");
    encode_channel_means(adain_, commands, held_output, scratch(most), slot(0));
    encode_channel_means(adain_, commands, rows(start, 0, most), scratch(most), slot(1));
    for (std::int64_t j = 0; j < made; ++j) {
        const std::int64_t first = (held_frames + j) * frame_tokens;
        encode_channel_means(adain_, commands, rows(start, first, frame_tokens),
                             scratch(frame_tokens), slot(2 + 2 * j));
        encode_channel_means(adain_, commands, rows(output, first, frame_tokens),
                             scratch(frame_tokens), slot(3 + 2 * j));
        encode_keep_exposure(seam_, commands, rows(output, first, frame_tokens), means(0), means(1),
                             means(2 + 2 * j), means(3 + 2 * j));
    }
    gpu_.wait(gpu_.commit(commands));
    // Each new frame's shift as the kernel added it, channel by channel, from the means read back:
    // slot k's mean of channel c is F32 element (2k + 1) channels + c.
    const runtime::HostBytes host = statistics.bytes();
    const auto mean = [&](std::int64_t index, std::int64_t channel) {
        return static_cast<double>(
            host.load<float>(static_cast<std::size_t>((2 * index + 1) * channels_ + channel)));
    };
    std::vector<double> shifts;
    for (std::int64_t j = 0; j < made; ++j) {
        double sum = 0.0;
        for (std::int64_t c = 0; c < channels_; ++c) {
            sum += std::abs((mean(0, c) - mean(1, c)) + (mean(2 + 2 * j, c) - mean(3 + 2 * j, c)));
        }
        shifts.push_back(sum / static_cast<double>(channels_));
    }
    return shifts;
}

}  // namespace kinomtl::ltx2
