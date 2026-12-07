// A reference video's first frames (media::VideoReader), each prepared at a stage's size as SDR
// codes or in the requested HDR working signal, then encoded together by LTX's conv video encoder.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

#include "engine/kernels/hdr.hpp"
#include "engine/kernels/image.hpp"
#include "engine/models/ltx2/conv_video_encoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::ltx2 {

class ReferenceEncoder {
   public:
    // The encoder of `vae`, an LTX-2.3 checkpoint or LTX-2.5's conv VAE file, run with
    // `options`. Throws kinomtl::Error as ltx2::ConvVideoEncoder does.
    ReferenceEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& vae,
                     const ConvVideoEncoder::Options& options = {});
    ~ReferenceEncoder();

    // The first `frames` frames of the video at `path`, 1 + 8k of them, at width x height,
    // multiples of the encoder's space scale (32): each fitted as `fit` says and taken as
    // `working`, the adapter's working signal, takes it, or as its codes without one
    // (kernels::encode_reference_in), then
    // encoded into `latent`, dense F16 [1 + k, height / 32, width / 32, 128], normalized. Throws
    // kinomtl::Error for a size or frame count the encoder does not take, a video that does not
    // cover the frames, or one whose frames change size.
    void encode(const std::filesystem::path& path, std::int64_t frames, std::int64_t width,
                std::int64_t height, std::optional<kernels::HdrWorking> working,
                kernels::ReferenceFit fit, const runtime::TensorView& latent,
                ReferenceFilter filter = ReferenceFilter::bilinear);

    // The last encode's prepared pixels: F16 [frames, height / 4, width / 4, 48], the patchified
    // encoder input, in memory the CPU can read.
    const runtime::TensorView& pixels() const noexcept [[clang::lifetimebound]] {
        return pixels_view_;
    }
    // The last encode's decoded frame size, as shown.
    std::int64_t frame_width() const noexcept { return frame_width_; }
    std::int64_t frame_height() const noexcept { return frame_height_; }
    // The bytes the last encode's activations and scratch took.
    std::size_t scratch_bytes() const noexcept { return encoder_.scratch_bytes(); }

   private:
    runtime::Gpu& gpu_;
    kernels::ImageKernels kernels_;
    ltx2::ConvVideoEncoder encoder_;
    runtime::Buffer pixels_;
    runtime::TensorView pixels_view_;
    std::int64_t frame_width_ = 0;
    std::int64_t frame_height_ = 0;
};

}  // namespace kinomtl::ltx2
