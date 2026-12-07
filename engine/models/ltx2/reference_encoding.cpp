#include "engine/models/ltx2/reference_encoding.hpp"

#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/media/video_reader.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

ReferenceEncoder::ReferenceEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& vae,
                                   const ConvVideoEncoder::Options& options)
    : gpu_(gpu), kernels_(gpu), encoder_(gpu, vae, ltx2::ConvEncoderConfig::ltx(vae), options) {}

ReferenceEncoder::~ReferenceEncoder() = default;

void ReferenceEncoder::encode(const std::filesystem::path& path, std::int64_t frames,
                              std::int64_t width, std::int64_t height,
                              std::optional<kernels::HdrWorking> working, kernels::ReferenceFit fit,
                              const runtime::TensorView& latent, ReferenceFilter filter) {
    const ltx2::ConvEncoderConfig& config = encoder_.config();
    const int scale = config.space_scale();
    const int time = config.time_scale();
    if (width <= 0 || height <= 0 || width % scale != 0 || height % scale != 0) {
        throw Error("a reference video's size must be positive multiples of " +
                    std::to_string(scale) + ", not " + std::to_string(width) + "x" +
                    std::to_string(height));
    }
    if (frames < 1 || (frames - 1) % time != 0) {
        throw Error("a reference video's frames must be 1 + " + std::to_string(time) + " k, not " +
                    std::to_string(frames));
    }
    const int patch = config.patch_size;
    const std::int64_t channels = config.in_channels * patch * patch;
    const std::int64_t rows = height / patch;
    const std::int64_t columns = width / patch;
    const auto frame_bytes = static_cast<std::size_t>(
        kernels::checked_product({rows, columns, channels, 2}, "reference frame bytes"));
    const auto bytes = static_cast<std::size_t>(kernels::checked_product(
        {static_cast<std::int64_t>(frame_bytes), frames}, "reference pixel bytes"));
    if (!pixels_.valid() || pixels_.size() < bytes) {
        pixels_ = gpu_.new_buffer(bytes, runtime::Storage::shared, runtime::Residency::activations,
                                  "reference video pixels");
    }
    pixels_view_ = runtime::view(pixels_, runtime::DType::f16, {frames, rows, columns, channels});
    media::VideoReader reader(gpu_, path);
    std::optional<kernels::ReferenceLanczos> lanczos;
    for (std::int64_t f = 0; f < frames; ++f) {
        runtime::Texture frame = reader.next();
        if (!frame.valid()) {
            throw Error("the reference video " + path.string() + " covers " + std::to_string(f) +
                        " of the run's " + std::to_string(frames) +
                        " frames; shorten the run or use a longer reference");
        }
        if (f == 0) {
            frame_width_ = frame.width();
            frame_height_ = frame.height();
            if (filter == ReferenceFilter::lanczos) {
                if (working) {
                    throw Error("Lanczos filtering takes an SDR reference clip");
                }
                lanczos.emplace(gpu_, frame.width(), frame.height(), width, height, fit);
            }
        } else if (frame.width() != frame_width_ || frame.height() != frame_height_) {
            throw Error("the reference video " + path.string() + " changes size at frame " +
                        std::to_string(f) + ", from " + std::to_string(frame_width_) + "x" +
                        std::to_string(frame_height_) + " to " + std::to_string(frame.width()) +
                        "x" + std::to_string(frame.height()));
        }
        // One commit a frame, so that each decoded frame goes back to the decoder's pool once its
        // work is done.
        runtime::CommandBuffer commands = gpu_.begin("prepare a reference frame");
        const auto output = runtime::view(pixels_, runtime::DType::f16, {rows, columns, channels},
                                          static_cast<std::size_t>(f) * frame_bytes);
        if (lanczos) {
            lanczos->encode(kernels_, commands, frame, output);
        } else {
            kernels::encode_reference_in(kernels_, commands, frame, working, fit, output);
        }
        gpu_.commit(commands);
    }
    // The GPU retires the filter buffers after the last frame that reads them.
    lanczos.reset();
    // Later commits are ordered after these.
    encoder_.encode(pixels_view_, latent);
}

}  // namespace kinomtl::ltx2
