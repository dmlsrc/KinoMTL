// LTX's audio VAE decoder: normalized audio latents to stereo log-mel spectrograms. LTX-2.3 and
// LTX-2.5 share it byte for byte, under the same key names.
//
// Activations are [rows of time][mel bins][channels] FP16, an FHWC activation of one frame, so the
// decoder runs on the video decoder's kernels: its 3x3 convolutions, causal along time, as
// F(6x6, 3x3) Winograd with one temporal tap; PixelNorm and SiLU band by band in each
// convolution's scratch; each upsampler (a nearest 2x upsample, a causal 3x3 convolution and its
// first row dropped) as one convolution of four phase filters placed by depth-to-space; and
// residuals added in place. The 1x1 shortcuts that change a residual block's width are conv1d
// products. Three activation slots hold the residual stream, a block's inner activation and a
// shortcut.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

struct AudioDecoderConfig {
    int latent_channels = 8;
    int base_channels = 128;
    int out_channels = 2;
    // One level per multiplier, run from the last to the first, each with res_blocks + 1
    // residual blocks and, but the first, an upsampler.
    std::vector<int> channel_multipliers = {1, 2, 4};
    int res_blocks = 2;
    int latent_bins = 16;
    float pixel_norm_eps = 1e-6f;

    // LTX-2.3's audio VAE decoder, which LTX-2.5 shares.
    static AudioDecoderConfig ltx();

    int levels() const noexcept { return static_cast<int>(channel_multipliers.size()); }
    int bottleneck_channels() const;
    // Mel bins of the output, and mel frames for a latent of `latent_frames`: each causal upsampler
    // doubles both and drops the first frame, 4 T - 3 at LTX's two.
    int mel_bins() const;
    std::int64_t mel_frames(std::int64_t latent_frames) const;
};

class AudioDecoder {
   public:
    struct Options {
        // The most bytes a Winograd band's transformed input, and its product, each take.
        std::size_t band_budget = std::size_t{128} << 20;
    };

    // Binds the decoder's tensors in `file`, a full LTX checkpoint or LTX-2.5's audio VAE file
    // (keys under "audio_vae."), mapping only their pages, and transforms every convolution's
    // filters. Throws kinomtl::Error, before any GPU work, for a missing, unexpected or misshapen
    // tensor.
    AudioDecoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                 const AudioDecoderConfig& config, const Options& options);
    ~AudioDecoder();

    const AudioDecoderConfig& config() const noexcept { return config_; }

    // Bytes the decoder holds: mapped checkpoint pages and transformed filters; and, after a
    // decode, its activation slots and scratch.
    struct Memory {
        std::size_t mapped = 0;
        std::size_t filters = 0;
        std::size_t activations = 0;
        std::size_t scratch = 0;
    };
    const Memory& memory() const noexcept { return memory_; }

    // Decodes `latent`, normalized [C, T, M] (F32, BF16 or F16 on the GPU, dense or a token-major
    // latent seen channels first, audio_channels_first_view), into `mel`, dense F16
    // [1, mel_frames(T), mel_bins(), out_channels] on the GPU, time first and channels last. Throws
    // kinomtl::Error for a latent of the wrong shape and if the mel is not finite.
    void decode(const runtime::TensorView& latent, const runtime::TensorView& mel);

    // Jobs that build the product pipelines a decoder of `config` runs, before one is made: for
    // runtime::run_concurrently or a PipelineBatch, on `kernels` or, built and dropped there, for
    // a decoder's own family to find compiled. They read `kernels`, which must outlive them.
    static std::vector<std::function<void()>> pipeline_builds(
        const kernels::ProductKernels& kernels, const AudioDecoderConfig& config);

   private:
    struct Layers;

    runtime::Gpu& gpu_;
    AudioDecoderConfig config_;
    Options options_;
    std::unique_ptr<VaeKernels> kernels_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // the mel
    std::unique_ptr<kernels::ProductKernels> products_;
    std::unique_ptr<runtime::FileWindows> windows_;
    std::unique_ptr<Layers> layers_;
    runtime::Buffer statistics_;  // F32 [2, C * M]: the stds, then the means
    Memory memory_;
};

}  // namespace kinomtl::ltx2
