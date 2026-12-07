#include "engine/models/ltx2/audio_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/values.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("LTX audio decode: ");

using runtime::Clock;
using runtime::DType;
using runtime::seconds_since;
using runtime::TensorView;

}  // namespace

TensorView DecodedAudio::view() const {
    const std::int64_t shape[] = {samples, channels};
    auto result = TensorView::dense(DType::f32, shape, pcm.gpu_address(), {});
    // Unlike a general tensor, decoded audio requires CPU storage for its entire PCM shape.
    result.host = runtime::HostBytes(pages.bytes()).subspan(0, result.nbytes());
    return result;
}

media::AudioSamples DecodedAudio::media_samples() const {
    return {pages.memory, data(), samples, channels, sample_rate};
}

std::span<float> DecodedAudio::data() const {
    const auto count = view().nbytes() / sizeof(float);
    if (reinterpret_cast<std::uintptr_t>(pages.memory.get()) % alignof(float) != 0) {
        throw Error("decoded audio requires float-aligned PCM storage");
    }
    // Pages owns page-aligned storage, and view() checks that the complete F32 shape fits it.
    // The decoder writes IEEE float samples there before returning this audio.
#pragma clang unsafe_buffer_usage begin
    return {static_cast<float*>(pages.memory.get()), count};
#pragma clang unsafe_buffer_usage end
}

std::vector<std::function<void()>> audio_pipeline_builds(const kernels::ProductKernels& kernels,
                                                         const AudioDecodeOptions& options) {
    std::vector<std::function<void()>> builds =
        ltx2::AudioDecoder::pipeline_builds(kernels, ltx2::AudioDecoderConfig::ltx());
    for (std::function<void()>& build :
         ltx2::Vocoder::pipeline_builds(kernels, ltx2::VocoderConfig::ltx(), {options.precision})) {
        builds.push_back(std::move(build));
    }
    return builds;
}

DecodedAudio decode_audio(runtime::Gpu& gpu, const runtime::SafetensorsFile& checkpoint,
                          const TensorView& latent, const AudioDecodeOptions& options,
                          AudioDecodeReport& report) {
    TensorView normalized = latent;
    if (latent.rank == 4 && latent.dim(0) == 1) {
        const std::int64_t shape[] = {latent.dim(1), latent.dim(2), latent.dim(3)};
        normalized = TensorView::dense(latent.dtype, shape, latent.address, latent.host);
    }
    if (normalized.rank != 3) {
        throw Error("the audio latent must be [1, C, T, M] or [C, T, M], not " + latent.describe());
    }
    const auto bind_start = Clock::now();
    ltx2::AudioDecoder decoder(gpu, checkpoint, ltx2::AudioDecoderConfig::ltx(), {});
    ltx2::Vocoder vocoder(gpu, checkpoint, ltx2::VocoderConfig::ltx(), {options.precision});
    report.bind_seconds = seconds_since(bind_start);

    const ltx2::AudioDecoderConfig& audio = decoder.config();
    const ltx2::VocoderConfig& vocoding = vocoder.config();
    DecodedAudio decoded;
    decoded.mel_frames = audio.mel_frames(normalized.dim(1));
    decoded.samples = vocoder.samples(decoded.mel_frames);
    decoded.channels = vocoding.channels;
    decoded.sample_rate = vocoding.output_rate;

    // The mel, [T][mel bin][channel] F16, inside a signal with zero guard rows for the vocoder's
    // first convolution; shared, so that it can be read back (mel_output).
    const std::int64_t mel_columns =
        static_cast<std::int64_t>(audio.mel_bins()) * audio.out_channels;
    runtime::Buffer mel_buffer = gpu.new_buffer(
        runtime::Signal::bytes(DType::f16, decoded.mel_frames, mel_columns, vocoder.mel_guard()),
        runtime::Storage::shared, runtime::Residency::activations, "mel");
    require(mel_buffer.size() % 4 == 0, "the mel's buffer must hold whole 32-bit words");
    const runtime::Signal mel = runtime::Signal::in(mel_buffer, DType::f16, decoded.mel_frames,
                                                    mel_columns, vocoder.mel_guard());
    const std::int64_t mel_shape[] = {1, decoded.mel_frames, audio.mel_bins(), audio.out_channels};
    {
        // Zeroed, and a given mel converted into it, on the GPU, queued before the decoder's and
        // the vocoder's work.
        const kernels::ValueKernels values(gpu);
        runtime::CommandBuffer commands = gpu.begin("audio decode: mel");
        kernels::encode_fill_zero(values, commands, mel_buffer.gpu_address(),
                                  static_cast<std::int64_t>(mel_buffer.size() / 4));
        if (options.mel_input != nullptr) {
            const TensorView& given = *options.mel_input;
            if (given.rank != 3 || given.dim(0) != decoded.mel_frames ||
                given.dim(1) != audio.mel_bins() || given.dim(2) != audio.out_channels) {
                throw Error("the mel to vocode must be [" + std::to_string(decoded.mel_frames) +
                            ", " + std::to_string(audio.mel_bins()) + ", " +
                            std::to_string(audio.out_channels) + "], not " + given.describe());
            }
            // Rounded to FP16 as the decoder's own mel is.
            kernels::encode_map(values, commands, given,
                                TensorView::dense(DType::f16, std::span(mel_shape).subspan(1),
                                                  mel.address, mel.host));
        }
        gpu.commit(commands);
    }
    if (options.mel_input == nullptr) {
        const auto decode_start = Clock::now();
        decoder.decode(normalized, TensorView::dense(DType::f16, mel_shape, mel.address, mel.host));
        report.decode_seconds = seconds_since(decode_start);
    }
    if (options.mel_output != nullptr) {
        // A given mel's conversion has no decode after it to wait for.
        gpu.finish();
        const std::size_t count = static_cast<std::size_t>(decoded.mel_frames * mel_columns);
        options.mel_output->resize(count);
        for (std::size_t index = 0; index < count; ++index) {
            (*options.mel_output)[index] = mel.host.load<_Float16>(index);
        }
    }

    decoded.pages = runtime::allocate_pages(
        static_cast<std::size_t>(decoded.samples * decoded.channels) * sizeof(float));
    decoded.pcm = gpu.wrap_memory(runtime::HostBytes(decoded.pages.bytes()), decoded.pages.memory,
                                  runtime::Residency::activations, "PCM");
    const auto vocode_start = Clock::now();
    vocoder.vocode(mel, decoded.view());
    report.vocode_seconds = seconds_since(vocode_start);
    report.decoder_memory = decoder.memory();
    report.vocoder_memory = vocoder.memory();
    return decoded;
}

}  // namespace kinomtl::ltx2
