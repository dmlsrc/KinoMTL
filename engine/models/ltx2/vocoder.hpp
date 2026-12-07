// LTX's vocoder with bandwidth extension: the audio decoder's stereo log-mel, 100 frames a second,
// to 48 kHz stereo PCM. LTX-2.3 and LTX-2.5 share it byte for byte, under the same key names.
//
// Two BigVGAN generators: the base generator synthesizes 16 kHz audio from the mel; its causal
// STFT's log-mel feeds the bandwidth extension, whose output, added to the base audio resampled 3x,
// is clipped to [-1, 1]. Each generator's stage is a transposed convolution and three AMP residual
// blocks of alias-free SnakeBeta activations and dilated convolutions, averaged. Both clips, the
// base generator's and the last, pass a value that is not finite unchanged, so that the
// waveform's finite check sees an overflow anywhere before them.
//
// Signals are time-major (runtime/tensor.hpp): every convolution is a product over the rows it
// reads, its zero padding read from guard rows. Five signal buffers sized for the largest stage
// serve every stage of both generators: the stage's input, a block's running state, the sum of
// the blocks, an activation's output and a dilated convolution's. The residual stream (the stage
// input, the block state and the sum), the activations' and convolutions' outputs, and the
// weights each keep a type of their own, F32 or F16 (Precision).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/kernels/vocoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// One BigVGAN generator.
struct VocoderGeneratorConfig {
    int in_channels = 128;  // two channels' mel bins
    int initial_channels = 1536;
    std::vector<int> upsample_rates;
    std::vector<int> upsample_kernels;
    std::vector<int> block_kernels = {3, 7, 11};
    std::vector<int> dilations = {1, 3, 5};
    bool clip_output = false;  // the base generator's final clamp to [-1, 1]

    // Samples per input frame: the product of the upsample rates.
    int upsampling() const;
    int final_channels() const;
};

struct VocoderConfig {
    VocoderGeneratorConfig base;
    VocoderGeneratorConfig extension;
    int input_rate = 16000;   // the base generator's
    int output_rate = 48000;  // the bandwidth extension's
    int n_fft = 512;
    int hop = 80;
    int mel_bins = 64;
    int channels = 2;

    // LTX-2.3's vocoder, which LTX-2.5 shares.
    static VocoderConfig ltx();
};

class Vocoder {
   public:
    // The types the vocoder keeps its signals and weights in.
    struct Precision {
        runtime::DType stream = runtime::DType::f32;   // stage inputs, block states, block sums
        runtime::DType inner = runtime::DType::f32;    // activation and convolution outputs
        runtime::DType weights = runtime::DType::f32;  // convolution weights (BF16 in the file)

        static Precision fp32() { return {}; }
        static Precision mixed() {
            return {runtime::DType::f32, runtime::DType::f16, runtime::DType::f16};
        }
        static Precision fp16() {
            return {runtime::DType::f16, runtime::DType::f16, runtime::DType::f16};
        }
    };
    struct Options {
        Precision precision;
    };

    // Binds the vocoder's tensors in `file`, a full LTX checkpoint or LTX-2.5's audio VAE file,
    // mapping only their pages, and rearranges every weight. Throws kinomtl::Error, before any
    // GPU work, for a missing or misshapen tensor.
    Vocoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file, const VocoderConfig& config,
            const Options& options);
    ~Vocoder();

    const VocoderConfig& config() const noexcept { return config_; }

    // Output samples per channel for a mel of `mel_frames` frames.
    std::int64_t samples(std::int64_t mel_frames) const;
    // The guard rows the mel signal needs.
    int mel_guard() const;

    struct Memory {
        std::size_t mapped = 0;
        std::size_t weights = 0;  // the rearranged weights
        std::size_t signals = 0;  // after a vocode: its signal buffers
    };
    const Memory& memory() const noexcept { return memory_; }

    // Jobs that build the product pipelines a vocoder of `config` and `precision` runs, before one
    // is made: for runtime::run_concurrently or a PipelineBatch, on `kernels` or, built and dropped
    // there, for a vocoder's own family to find compiled. They read `kernels` and `config`, which
    // must outlive them.
    static std::vector<std::function<void()>> pipeline_builds(
        const kernels::ProductKernels& kernels, const VocoderConfig& config,
        const Precision& precision);

    // Vocodes `mel`, F16 [T, 2 mel_bins] with at least mel_guard() zero guard rows: the audio
    // decoder's [T, mel bin, channel] output, column m * 2 + c. Writes `pcm`, dense F32
    // [samples(T), channels], interleaved, in [-1, 1]. Throws kinomtl::Error for a mel of the
    // wrong shape and if the waveform is not finite.
    void vocode(const runtime::Signal& mel, const runtime::TensorView& pcm);

   private:
    struct Generator;
    struct Buffers;
    // Builds the product pipelines a vocode runs, before it runs.
    void build_pipelines() const;
    void synthesize(const Generator& generator, const runtime::Signal& input,
                    const runtime::Signal& output, Buffers& buffers, const std::string& label);

    runtime::Gpu& gpu_;
    VocoderConfig config_;
    Options options_;
    std::unique_ptr<kernels::ProductKernels> products_;
    std::unique_ptr<VocoderKernels> kernels_;
    std::unique_ptr<kernels::ValueKernels> values_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // the waveform
    std::unique_ptr<runtime::FileWindows> windows_;
    std::unique_ptr<Generator> base_;
    std::unique_ptr<Generator> extension_;
    std::unique_ptr<kernels::ProductWeights> stft_basis_;  // F32 [n_fft][n_fft + 2]
    std::unique_ptr<kernels::ProductWeights> mel_basis_;   // F32 [n_fft / 2 + 1][mel_bins]
    runtime::Buffer snake_parameters_;  // every activation's filters and per-channel parameters
    runtime::Buffer skip_taps_;         // F32 [43]
    Memory memory_;
};

}  // namespace kinomtl::ltx2
