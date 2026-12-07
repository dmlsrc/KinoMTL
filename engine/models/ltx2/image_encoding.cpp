#include "engine/models/ltx2/image_encoding.hpp"

#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

ImageEncoder::ImageEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& vae)
    : gpu_(gpu),
      kernels_(gpu),
      encoder_(gpu, vae, ltx2::ConvEncoderConfig::ltx(vae), ltx2::ConvVideoEncoder::Options{}) {}

ImageEncoder::~ImageEncoder() = default;

void ImageEncoder::encode(const media::DecodedImage& image, std::int64_t width, std::int64_t height,
                          const runtime::TensorView& latent,
                          std::optional<kernels::HdrAuthoring> hdr) {
    if (image.exr && !hdr) {
        throw Error("an EXR image condition needs an HDR run, which says what its samples hold");
    }
    const ltx2::ConvEncoderConfig& config = encoder_.config();
    const int scale = config.space_scale();
    if (width <= 0 || height <= 0 || width % scale != 0 || height % scale != 0) {
        throw Error("an image condition's size must be positive multiples of " +
                    std::to_string(scale) + ", not " + std::to_string(width) + "x" +
                    std::to_string(height));
    }
    const int patch = config.patch_size;
    const std::int64_t channels = config.in_channels * patch * patch;
    const auto bytes = static_cast<std::size_t>(height / patch * (width / patch) * channels) * 2;
    if (!pixels_.valid() || pixels_.size() < bytes) {
        pixels_ = gpu_.new_buffer(bytes, runtime::Storage::shared, runtime::Residency::activations,
                                  "image condition pixels");
    }
    pixels_view_ =
        runtime::view(pixels_, runtime::DType::f16, {height / patch, width / patch, channels});
    runtime::Buffer stored =
        gpu_.wrap_memory(runtime::HostBytes(image.pixels()), image.pages.memory,
                         runtime::Residency::media, "image condition");
    runtime::CommandBuffer commands = gpu_.begin("prepare an image condition");
    if (image.exr) {
        kernels::encode_image_in_exr(
            kernels_, commands,
            runtime::view(stored, runtime::DType::f32, {image.height, image.width, 4}), *hdr,
            pixels_view_);
    } else {
        kernels::encode_image_in(
            kernels_, commands,
            runtime::view(stored, runtime::DType::u8, {image.height, image.width, 4}),
            image.orientation, pixels_view_);
    }
    gpu_.commit(commands);
    // Later commits are ordered after this one; the wrapped image stays mapped until it is done.
    encoder_.encode(pixels_view_, latent);
}

}  // namespace kinomtl::ltx2
