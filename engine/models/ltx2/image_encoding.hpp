// An image condition's latent: the decoded image (media::read_image) prepared at a stage's size by
// the image kernel, then encoded by LTX's conv video encoder. An EXR is prepared by the EXR kernel
// as the ACEScct codes an HDR run's encoder takes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "engine/kernels/hdr.hpp"
#include "engine/kernels/image.hpp"
#include "engine/media/image_reader.hpp"
#include "engine/models/ltx2/conv_video_encoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class ImageEncoder {
   public:
    // The encoder of `vae`, an LTX-2.3 checkpoint or LTX-2.5's conv VAE file. Throws
    // kinomtl::Error as ltx2::ConvVideoEncoder does.
    ImageEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& vae);
    ~ImageEncoder();

    // `image` at width x height, multiples of the encoder's space scale (32): its pixels prepared,
    // then encoded into `latent`, dense F16 [height / 32, width / 32, 128], normalized; an EXR's
    // samples taken as `hdr` says they hold. Throws kinomtl::Error for a size the encoder does not
    // take, or an EXR without `hdr`.
    void encode(const media::DecodedImage& image, std::int64_t width, std::int64_t height,
                const runtime::TensorView& latent,
                std::optional<kernels::HdrAuthoring> hdr = std::nullopt);

    // The last encode's prepared pixels: F16 [height / 4, width / 4, 48], the patchified
    // encoder input kernels::encode_image_in writes, in memory the CPU can read.
    const runtime::TensorView& pixels() const noexcept [[clang::lifetimebound]] {
        return pixels_view_;
    }
    // The bytes the last encode's activations and scratch took.
    std::size_t scratch_bytes() const noexcept { return encoder_.scratch_bytes(); }

   private:
    runtime::Gpu& gpu_;
    kernels::ImageKernels kernels_;
    ltx2::ConvVideoEncoder encoder_;
    runtime::Buffer pixels_;
    runtime::TensorView pixels_view_;
};

}  // namespace kinomtl::ltx2
