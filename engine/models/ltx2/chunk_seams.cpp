#include "engine/models/ltx2/chunk_seams.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("LTX chunk seams: ");

// Frames [first, first + count) of `frames`, a dense [frames, height, width, 3] view.
TensorView frames_part(const TensorView& frames, std::int64_t first, std::int64_t count) {
    const std::size_t frame_bytes = frames.nbytes() / static_cast<std::size_t>(frames.dim(0));
    const std::size_t offset = static_cast<std::size_t>(first) * frame_bytes;
    const std::int64_t shape[] = {count, frames.dim(1), frames.dim(2), frames.dim(3)};
    return TensorView::dense(
        frames.dtype, shape, frames.address + offset,
        frames.host.subspan(offset, static_cast<std::size_t>(count) * frame_bytes));
}

// The frames of `frames`, a dense [frames, height, width, 3] view, as rows of a frame's values.
TensorView frame_rows(const TensorView& frames) {
    const std::int64_t shape[] = {frames.dim(0), frames.dim(1) * frames.dim(2) * frames.dim(3)};
    return TensorView::dense(frames.dtype, shape, frames.address, frames.host);
}

}  // namespace

ChunkSeams::ChunkSeams(runtime::Gpu& gpu, FrameSink& out, std::int64_t height, std::int64_t width,
                       std::int64_t most_blend)
    : gpu_(gpu), out_(out), values_(gpu), seam_(gpu), height_(height), width_(width) {
    if (most_blend > 0) {
        frames_ = gpu.new_buffer(static_cast<std::size_t>(most_blend * height * width * 3) * 2,
                                 runtime::Storage::shared, runtime::Residency::activations,
                                 "chunk seam frames");
    }
}

void ChunkSeams::begin(const ChunkLayout& chunk) {
    chunk_ = chunk;
    blend_in_ = held_;
    blended_ = 0;
    require(blend_in_ <= chunk.carried_in,
            "a chunk's seam blends no more frames than the chunk carries in");
}

void ChunkSeams::consume(const TensorView& frames, std::int64_t first_frame) {
    const std::int64_t drop_end = chunk_.carried_in - blend_in_;
    const std::int64_t blend_end = chunk_.carried_in;
    const std::int64_t own_end = chunk_.frames - chunk_.blend_out;
    const std::int64_t end = first_frame + frames.dim(0);
    for (std::int64_t at = first_frame; at < end;) {
        if (at < drop_end) {
            at = std::min(end, drop_end);
        } else if (at < blend_end) {
            const std::int64_t upto = std::min(end, blend_end);
            blend(frames_part(frames, at - first_frame, upto - at), at - drop_end);
            at = upto;
        } else if (at < own_end) {
            const std::int64_t upto = std::min(end, own_end);
            out_.consume(frames_part(frames, at - first_frame, upto - at), chunk_.start + at);
            at = upto;
        } else {
            hold(frames_part(frames, at - first_frame, end - at), at - own_end);
            at = end;
        }
    }
}

void ChunkSeams::finish() const {
    require(held_ == 0 && blended_ == blend_in_, "the chunk seams ended with frames held");
}

TensorView ChunkSeams::held_frames(std::int64_t first, std::int64_t count) const {
    const std::int64_t frame_values = height_ * width_ * 3;
    const std::int64_t shape[] = {count, height_, width_, 3};
    return runtime::view(frames_, DType::f16, shape,
                         static_cast<std::size_t>(first * frame_values) * 2);
}

void ChunkSeams::blend(const TensorView& incoming, std::int64_t index) {
    const std::int64_t count = incoming.dim(0);
    runtime::CommandBuffer commands = gpu_.begin("chunk seam crossfade");
    encode_crossfade(seam_, commands, held_frames(index, count), incoming, index, blend_in_);
    gpu_.wait(gpu_.commit(commands));
    blended_ += count;
    if (blended_ == blend_in_) {
        out_.consume(held_frames(0, blend_in_), chunk_.start + chunk_.carried_in - blend_in_);
        held_ = 0;
    }
}

void ChunkSeams::hold(const TensorView& incoming, std::int64_t index) {
    require(held_ == index, "a chunk's held frames arrive in order");
    const std::int64_t count = incoming.dim(0);
    runtime::CommandBuffer commands = gpu_.begin("chunk seam hold");
    kernels::encode_map(values_, commands, frame_rows(incoming),
                        frame_rows(held_frames(index, count)));
    gpu_.wait(gpu_.commit(commands));
    held_ += count;
}

DecodedAudio stitch_audio(runtime::Gpu& gpu, std::span<const DecodedAudio> parts,
                          std::span<const ChunkLayout> chunks, const FrameRate& rate) {
    require(!parts.empty() && parts.size() == chunks.size(),
            "a chunked run's audio has a part for each chunk");
    const int channels = parts.front().channels;
    const int sample_rate = parts.front().sample_rate;
    for (const DecodedAudio& part : parts) {
        require(part.channels == channels && part.sample_rate == sample_rate,
                "the chunks' audio must share its channels and rate");
    }
    // A clip time in frames as a sample: frame / fps * rate, to nearest, in double.
    const auto sample_of = [&](double frame) {
        return static_cast<std::int64_t>(
            std::llround(frame * sample_rate * static_cast<double>(rate.denominator) /
                         static_cast<double>(rate.numerator)));
    };
    const std::int64_t fade =
        std::max<std::int64_t>(1, std::llround(kAudioSeamSeconds * sample_rate));
    std::vector<std::int64_t> offsets, boundaries;
    for (const ChunkLayout& chunk : chunks) {
        offsets.push_back(sample_of(static_cast<double>(chunk.start)));
        boundaries.push_back(sample_of(static_cast<double>(chunk.start) +
                                       static_cast<double>(chunk.carried_in) / 2.0));
    }
    const std::int64_t total = offsets.back() + parts.back().samples;
    DecodedAudio stitched;
    stitched.channels = channels;
    stitched.sample_rate = sample_rate;
    stitched.samples = total;
    for (const DecodedAudio& part : parts) {
        stitched.mel_frames += part.mel_frames;
    }
    stitched.pages =
        runtime::allocate_pages(static_cast<std::size_t>(total * channels) * sizeof(float));
    stitched.pcm = gpu.wrap_memory(runtime::HostBytes(stitched.pages.bytes()),
                                   stitched.pages.memory, runtime::Residency::activations, "PCM");
    const std::span<float> out = stitched.data();
    // Clip samples [from, to) of chunk k, every channel's, from its own samples.
    const auto source = [&](std::size_t k, std::int64_t from, std::int64_t to) {
        require(from >= offsets[k] && to - offsets[k] <= parts[k].samples,
                "chunk " + std::to_string(k) + "'s audio does not cover samples " +
                    std::to_string(from) + " to " + std::to_string(to) + " of the clip");
        return std::span<const float>(parts[k].data())
            .subspan(static_cast<std::size_t>((from - offsets[k]) * channels),
                     static_cast<std::size_t>((to - from) * channels));
    };
    for (std::size_t k = 0; k < parts.size(); ++k) {
        const bool last = k + 1 == parts.size();
        const std::int64_t from = k == 0 ? 0 : boundaries[k];
        const std::int64_t to = last ? total : boundaries[k + 1] - fade;
        if (to > from) {
            std::ranges::copy(source(k, from, to),
                              out.begin() + static_cast<std::ptrdiff_t>(from * channels));
        }
        if (last) {
            break;
        }
        const std::int64_t fade_from = boundaries[k + 1] - fade;
        const std::span<const float> left = source(k, fade_from, boundaries[k + 1]);
        const std::span<const float> right = source(k + 1, fade_from, boundaries[k + 1]);
        for (std::int64_t i = 0; i < fade; ++i) {
            const double phase = fade == 1 ? 0.0 : static_cast<double>(i) / (fade - 1);
            const auto weight_out = static_cast<float>(std::cos(phase * std::numbers::pi / 2));
            const auto weight_in = static_cast<float>(std::sin(phase * std::numbers::pi / 2));
            for (int c = 0; c < channels; ++c) {
                const auto at = static_cast<std::size_t>(i * channels + c);
                out[static_cast<std::size_t>(fade_from * channels) + at] =
                    left[at] * weight_out + right[at] * weight_in;
            }
        }
    }
    return stitched;
}

}  // namespace kinomtl::ltx2
