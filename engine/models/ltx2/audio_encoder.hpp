// LTX's audio VAE encoder and its front end: a waveform, resampled to 16 kHz when it is not, into
// a stereo log-mel spectrogram, then through the encoder into the normalized means the
// transformer's audio stream holds, [T', 128] token-major FP16. LTX-2.3 and LTX-2.5 share it byte
// for byte, under the same key names.
//
// The front end runs in FP32 (the spectrogram family): the log keeps bands down to 1e-5, far below
// a loud frame's peak, where FP16's rounding of the transform would bury them. The encoder runs on
// the audio decoder's kernels: activations [rows of time][mel bins][channels] FP16, an FHWC
// activation of one frame; its 3x3 convolutions, causal along time, as F(6x6, 3x3) Winograd with
// one temporal tap; PixelNorm and SiLU band by band in each convolution's scratch; residuals added
// in place; the 1x1 shortcuts that change a block's width as conv1d products. A stride-2
// downsampling (two rows of zeros before and none after in time, none before and one after in
// mel) is its causal stride-1 convolution's even rows and odd columns, which the Winograd output
// transform alone stores. The output convolution computes the means alone, the first half of its
// weight, in FP32, and one kernel normalizes them into the token-major latent. On loud music,
// speech and clipped noise the activations stay below 110, far inside FP16's range.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/spectrogram.hpp"
#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::ltx2 {

struct AudioEncoderConfig {
    // The encoder: the log-mel's channels, then one level per multiplier, each with res_blocks
    // residual blocks and, but the last, a stride-2 downsampling; two middle blocks; and an output
    // convolution to 2 latent_channels, whose first half, the means, is kept.
    int in_channels = 2;
    int base_channels = 128;
    std::vector<int> channel_multipliers = {1, 2, 4};
    int res_blocks = 2;
    int latent_channels = 8;
    int mel_bins = 64;
    float pixel_norm_eps = 1e-6f;
    // The front end: audio at sample_rate, n_fft-point frames hop samples apart, slaney mel bands
    // from f_min to f_max, log(max(mel, log_floor)); other rates resampled first.
    int sample_rate = 16000;
    int n_fft = 1024;
    int hop = 160;
    double f_min = 0.0;
    double f_max = 8000.0;
    float log_floor = 1e-5f;
    kernels::Resampling resampling;

    // LTX-2.3's audio VAE encoder, which LTX-2.5 shares.
    static AudioEncoderConfig ltx();
    // The encoder `file` holds (keys under "audio_vae.", as ltx()'s), with ltx()'s front end: the
    // input and base channels from conv_in's weight, the levels and residual blocks from the
    // down.L.block.B keys, each level's multiplier from its first block's conv1, the latent
    // channels from conv_out (half its outputs), and the mel bins from the statistics' features
    // (latent channels times the bins left after the downsamplings). The encoder made from it
    // checks every tensor against it. Throws kinomtl::Error for a file without the encoder's
    // conv_in or with a structure these do not describe.
    static AudioEncoderConfig ltx(const runtime::SafetensorsFile& file);

    int levels() const noexcept { return static_cast<int>(channel_multipliers.size()); }
    // The widest level's channels, which the middle blocks and the output convolution take.
    int top_channels() const;
    // The latent's mel bins, the input's halved (rounding down) at each downsampling, and the
    // features of a latent frame: latent channels times bins.
    int latent_bins() const;
    int latent_features() const;
    // Frames of `frames` frames of audio at `rate` once resampled to sample_rate.
    std::int64_t resampled_frames(std::int64_t frames, int rate) const;
    // Mel frames of `samples` samples at sample_rate: 1 + samples / hop.
    std::int64_t mel_frames(std::int64_t samples) const;
    // Latent frames of `mel_frames` mel frames: halved, rounding up, at each downsampling.
    std::int64_t latent_frames(std::int64_t mel_frames) const;
    // The fewest samples at sample_rate the front end takes: more than half a transform, which
    // its frames reflect at each end.
    std::int64_t min_samples() const noexcept { return n_fft / 2 + 1; }
    kernels::MelScale mel_scale() const;
};

// For validation, where AudioEncoder::encode() also writes its front end's results: the audio at
// the encoder's rate, F32 [frames, channels] interleaved (the input itself when it is at that
// rate), and the log-mel the encoder reads, before its rounding to FP16, F32 [mel frames,
// mel_bins, in_channels].
struct AudioFrontEndOutputs {
    const runtime::TensorView* resampled = nullptr;
    const runtime::TensorView* mel = nullptr;
};

class AudioEncoder {
   public:
    struct Options {
        // The most bytes a Winograd band's transformed input, and its product, each take.
        std::size_t band_budget = std::size_t{128} << 20;
        // Output channels whose filters each convolution transforms as it runs, into scratch: the
        // encoder runs once for a clip, so transforming them as it runs costs what transforming
        // them ahead would, and holds one layer's at a time (32 MiB at LTX's widest) instead of
        // all (287 MiB). 0 keeps every convolution's transformed filters from construction.
        int filter_slab = 512;
        // The convolutions that keep their Winograd-transformed input in FP32 (the output layer
        // is conv_out), for measurements.
        Fp32Transforms fp32_transforms = Fp32Transforms::none;
    };

    // Binds the encoder's tensors in `file`, a full LTX checkpoint or LTX-2.5's audio VAE file
    // (keys under "audio_vae."), mapping only their pages, and builds the front end's
    // filterbank. Throws kinomtl::Error, before any GPU work, for a missing, unexpected or
    // misshapen tensor.
    AudioEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                 const AudioEncoderConfig& config, const Options& options);
    ~AudioEncoder();

    const AudioEncoderConfig& config() const noexcept { return config_; }

    // Bytes the encoder holds: mapped checkpoint pages, transformed filters and shortcut weights;
    // and, after an encode, its activation slots and scratch.
    struct Memory {
        std::size_t mapped = 0;
        std::size_t filters = 0;
        std::size_t activations = 0;
        std::size_t scratch = 0;
    };
    const Memory& memory() const noexcept { return memory_; }

    // Encodes `waveform`, F32 [frames, channels] on the GPU with its channels interleaved (one, fed
    // to every input channel, or in_channels), at `sample_rate` Hz, into `latent`, dense F16
    // [latent_frames(mel_frames(resampled_frames(frames, rate))), latent_features()] token-major:
    // the normalized means. Commits its own work and waits for it. Throws kinomtl::Error for views
    // of another type or shape, audio shorter than min_samples() once resampled, and a latent that
    // is not finite.
    void encode(const runtime::TensorView& waveform, int sample_rate,
                const runtime::TensorView& latent, const AudioFrontEndOutputs& front_end = {});
    // For validation: encodes a given log-mel, F32, F16 or BF16 [mel frames, mel_bins,
    // in_channels], rounded to FP16 as the encoder reads its own, into `latent` as encode() does.
    void encode_mel(const runtime::TensorView& mel, const runtime::TensorView& latent);

    // Jobs that build the product pipelines an encoder of `config` runs, before one is made: for
    // runtime::run_concurrently or a PipelineBatch, on `kernels` or, built and dropped there, for
    // an encoder's own family to find compiled. They read `kernels`, which must outlive them.
    static std::vector<std::function<void()>> pipeline_builds(
        const kernels::ProductKernels& kernels, const AudioEncoderConfig& config);

   private:
    struct Layers;
    struct Plan;

    // The slots, scratch and band rows for `mel_frames` mel frames, with room in slot 2 for
    // `front_bytes` of front-end audio.
    Plan plan(std::int64_t mel_frames, std::size_t front_bytes);
    // The encoder from the log-mel in slot 0 to `latent`.
    void run_layers(const Plan& plan, const runtime::TensorView& latent);

    runtime::Gpu& gpu_;
    AudioEncoderConfig config_;
    Options options_;
    std::unique_ptr<VaeKernels> kernels_;
    std::unique_ptr<kernels::SpectrogramKernels> spectrogram_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // the latent
    std::unique_ptr<kernels::ProductKernels> products_;
    std::unique_ptr<runtime::FileWindows> windows_;
    std::unique_ptr<Layers> layers_;
    runtime::Buffer statistics_;  // F32 [2, features]: the stds, then the means
    runtime::Buffer filterbank_;  // F32 [mel_bins, n_fft / 2 + 1]
    Memory memory_;
};

}  // namespace kinomtl::ltx2
