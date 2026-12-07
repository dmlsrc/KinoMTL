// LTX's conv video encoder, on the Winograd convolution and LTX's VAE kernels: an image's or a
// video's patchified pixels through conv_in, the nine down blocks and conv_out after PixelNorm and
// SiLU, its 128 means kept and normalized by the per-channel statistics, the latent an image
// condition's or a reference video's tokens hold. LTX-2.3 and LTX-2.5 share it byte for byte;
// only the key prefix differs.
//
// An image is one frame, which each causal 3x3x3 convolution sees in all three of its temporal
// taps, so each runs as a 3x3 one with the taps summed (WinogradConv3d::Options::sum_taps); and a
// downsampling that halves time pads the frame to two equal ones, so it stores each value for
// both. Several frames, 1 + 8k of them, take the same convolutions causal in time, the first
// frame repeated twice before them (Options::causal_time), and a downsampling that halves time
// takes the first frame once more, as LTX's encoder does; k + 1 latent frames come out. Every
// layer transforms its filters as it runs, in slabs: one encode runs each layer once, so keeping
// them would save nothing. Activations are FP16 but for the residual stream's tail
// (Options::fp32_tail).
#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::ltx2 {

// One block of the encoder, in the checkpoint config's order, which the encoder runs.
struct ConvEncoderBlock {
    enum class Kind { res, compress_space, compress_time, compress_all };
    Kind kind;
    // A res block's residual blocks, or the factor a compress block multiplies channels by.
    int count;
};

struct ConvEncoderConfig {
    int in_channels = 3;
    int latent_channels = 128;
    int base_channels = 128;
    int patch_size = 4;
    std::vector<ConvEncoderBlock> blocks;

    // LTX-2.3's conv video VAE encoder, which LTX-2.5 shares.
    static ConvEncoderConfig ltx();
    // LTX's encoder at the width `file` holds it: ltx() with conv_in's output channels, 128 in
    // LTX's own files, as the base channels. Throws kinomtl::Error for a file without the
    // encoder's conv_in.
    static ConvEncoderConfig ltx(const runtime::SafetensorsFile& file);

    // Pixels per latent pixel: the patch times each spatial compression.
    int space_scale() const;
    // Frames per latent frame after the first: 2 for each compression of time.
    int time_scale() const;
};

class ConvVideoEncoder {
   public:
    struct Options {
        // The most bytes a Winograd band's transformed input, and its product, each take; a band
        // is at least one tile row however large that is.
        std::size_t band_budget = std::size_t{128} << 20;
        // Output channels whose filters each layer transforms at once.
        int filter_slab = 512;
        // The residual stream in FP32 from the last downsampling through conv_out's PixelNorm,
        // where LTX's activations leave FP16's range: they reach 2.1e5 there on a photo. Every
        // convolution still reads FP16, PixelNorm's normalized rows.
        bool fp32_tail = true;
        // The layers that keep their Winograd-transformed input in FP32 (the output layer is
        // conv_out), for measurements.
        Fp32Transforms fp32_transforms = Fp32Transforms::none;
    };

    // Binds the encoder's tensors in `file`, a full LTX checkpoint (keys under "vae.") or a conv
    // VAE file (keys without a prefix), mapping only their pages. Throws kinomtl::Error, before
    // any GPU work, for a missing, unexpected or misshapen tensor.
    ConvVideoEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                     const ConvEncoderConfig& config, const Options& options);
    ~ConvVideoEncoder();

    const ConvEncoderConfig& config() const noexcept { return config_; }

    // Encodes one image, `pixels` dense F16 [H / p, W / p, C p^2] patchified as
    // kernels::encode_image_in leaves them (p the patch size, C the input channels), into
    // `latent`, dense F16 [H / s, W / s, latent channels] channels last (s the space scale), the
    // normalized means: (mean - mean of means) / std of means per channel. Or F frames, `pixels`
    // [F, H / p, W / p, C p^2] with F = 1 + t k (t the time scale), into `latent`
    // [1 + k, H / s, W / s, latent channels]. H and W must be multiples of s. The first encode of
    // several frames builds their convolutions. Commits its own work and waits for it. Throws
    // kinomtl::Error for views of another type or shape, and for a latent that is not finite.
    void encode(const runtime::TensorView& pixels, const runtime::TensorView& latent);

    // The bytes the last encode's activations and scratch took.
    std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }

   private:
    struct Layers;

    // Builds and prepares the convolutions for several frames, once.
    void build_frame_convs();

    runtime::Gpu& gpu_;
    ConvEncoderConfig config_;
    Options options_;
    std::unique_ptr<VaeKernels> kernels_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // the encoded latent
    std::unique_ptr<runtime::FileWindows> windows_;
    std::unique_ptr<Layers> layers_;
    runtime::Buffer statistics_;  // F32 [2, latent channels]: std, then mean
    std::size_t scratch_bytes_ = 0;
};

}  // namespace kinomtl::ltx2
