// LTX's spatial x2 latent upscaler, between the two stages of the distilled recipe: a normalized
// video latent at half size to one at full size. LTX-2.3 and LTX-2.5 share it byte for byte.
//
// After Diffusers' LTX-2 latent upsampler: the latent denormalized with the video VAE's statistics;
// a 3x3x3 convolution to the middle width, GroupNorm and SiLU; residual blocks (convolution,
// GroupNorm and SiLU, convolution, GroupNorm, the residual, SiLU); a 3x3 convolution of each frame
// to four times the width and a 2x pixel shuffle; residual blocks again; a 3x3x3 convolution back
// to the latent's channels; and normalization. Its convolutions pad with zeros on every side, time
// included. They run on the conv decoders' banded Winograd kernels, FP16 with FP32 tap sums, and
// GroupNorm keeps FP32 statistics and affine values.
//
// Latents are token-major FP16 [F * H * W, 128], as the transformer reads and writes them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "engine/kernels/group_norm.hpp"
#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// The upscaler's widths, read from its tensors.
struct SpatialUpscalerConfig {
    int latent_channels = 128;
    int mid_channels = 1024;
    int blocks_per_stage = 4;
    int groups = 32;    // GroupNorm's, as LTX builds it
    float eps = 1e-5f;  // GroupNorm's default, as LTX builds it

    // The configuration of the upscaler in `file`: the widths from its first and last
    // convolutions, the blocks from its residual blocks' keys. Throws kinomtl::Error for a file
    // that is not LTX's 2x spatial upscaler.
    static SpatialUpscalerConfig of(const runtime::SafetensorsFile& file);
};

struct SpatialUpscalerOptions {
    // The most bytes a Winograd band's transformed input, and its product, each take.
    std::size_t band_budget = std::size_t{128} << 20;
};

class SpatialUpscaler {
   public:
    using Options = SpatialUpscalerOptions;

    // Bytes the upscaler holds and its last run took, for reports.
    struct Memory {
        std::size_t mapped = 0;       // the file's pages holding its tensors
        std::size_t filters = 0;      // resident transformed filters
        std::size_t activations = 0;  // the three slots
        std::size_t scratch = 0;      // Winograd bands, the transient filter slab, GroupNorm sums
    };

    // Binds the upscaler in `upscaler`, mapping its tensors, and the latent statistics of the
    // video VAE in `vae` (an LTX-2.3 checkpoint or a conv VAE file). Throws kinomtl::Error, before
    // any GPU work, for a missing, unexpected or misshapen tensor.
    SpatialUpscaler(runtime::Gpu& gpu, const runtime::SafetensorsFile& upscaler,
                    const runtime::SafetensorsFile& vae, const Options& options = {});
    ~SpatialUpscaler();

    const SpatialUpscalerConfig& config() const noexcept { return config_; }

    // Upscales `latent`, a normalized token-major F16 latent of frames x height x width, into
    // `output`, F16 [frames * 2 height * 2 width, latent channels], normalized and token-major,
    // waiting for the GPU. Throws kinomtl::Error for latents of other shapes, and if the output is
    // not finite.
    void upscale(const runtime::TensorView& latent, std::int64_t frames, std::int64_t height,
                 std::int64_t width, const runtime::TensorView& output);

    const Memory& memory() const noexcept { return memory_; }

   private:
    struct Layers;

    runtime::Gpu& gpu_;
    SpatialUpscalerConfig config_;
    Options options_;
    std::unique_ptr<VaeKernels> kernels_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // the upscaled latent
    std::unique_ptr<kernels::GroupNormKernels> norms_;
    std::unique_ptr<runtime::FileWindows> windows_;
    std::unique_ptr<Layers> layers_;
    runtime::Buffer statistics_;  // F32 [2, latent channels]: std, then mean
    Memory memory_;
};

}  // namespace kinomtl::ltx2
