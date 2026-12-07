// LTX's audio VAE encoder with its front end, on a small configuration of its structure (three
// levels of one residual block, PixelNorm and SiLU, width-changing blocks' 1x1 shortcuts, two
// stride-2 downsamplings, the middle blocks, an output convolution whose means alone are kept),
// with synthetic BF16 weights in a file keyed as LTX's ("audio_vae.encoder.", a decoder tensor
// among them, the patchified latent statistics), against the same encoder computed in double on
// the CPU: the log-mel of the waveform (resampled first from 48 kHz), causal 3x3 convolutions,
// each downsampling as LTX pads it (two rows of zeros before in time, one column after in mel)
// with stride 2, conv_out's first half normalized by (channel, mel bin) feature into the
// token-major latent. Mono audio feeds both channels. Two runs of one build give the same bits,
// and a given log-mel, the one the front end wrote, gives them too. The configuration read from
// the file is the small one; the encoder refuses audio too short for the spectrogram, a
// misshapen, missing or unexpected tensor, a latent of the wrong shape, and an output
// convolution whose bias drives the latent past FP16's range.
#include "engine/models/ltx2/audio_encoder.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "tests/engine/kernels/spectrogram_reference.hpp"
#include "tests/engine/kernels/winograd_reference.hpp"
#include "tests/engine/models/ltx2/audio_encoder_fixture.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using kernels::VolumeShape;
using ltx2::AudioEncoder;
using ltx2::AudioEncoderConfig;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;
using test::Stored;

AudioEncoderConfig small_config() {
    AudioEncoderConfig config;
    config.base_channels = 8;
    config.channel_multipliers = {1, 2, 4};
    config.res_blocks = 1;
    config.latent_channels = 4;
    config.mel_bins = 16;
    return config;
}

using test::audio_encoder::Conv;
using test::audio_encoder::make_model;
using test::audio_encoder::Model;
using test::audio_encoder::write_checkpoint;

// The 1x1 shortcut: a product over channels at every pixel.
std::vector<double> pointwise(const Conv& conv, const std::vector<double>& x,
                              const VolumeShape& shape) {
    const std::int64_t pixels = shape.frames * shape.height * shape.width;
    std::vector<double> y(static_cast<std::size_t>(pixels * conv.out));
    for (std::int64_t p = 0; p < pixels; ++p) {
        for (int o = 0; o < conv.out; ++o) {
            double sum = conv.bias.values[static_cast<std::size_t>(o)];
            for (int i = 0; i < conv.in; ++i) {
                sum += conv.weight.values[static_cast<std::size_t>(o * conv.in + i)] *
                       x[static_cast<std::size_t>(p * conv.in + i)];
            }
            y[static_cast<std::size_t>(p * conv.out + o)] = sum;
        }
    }
    return y;
}

// LTX's downsampling as it runs it: zero padding of two rows before and none after in time, none
// before and one after in mel, then a 3x3 convolution of stride 2; ceil(T / 2) rows and
// floor(M / 2) columns come out.
std::vector<double> downsample_exact(const Conv& conv, const std::vector<double>& x,
                                     VolumeShape& shape) {
    const std::int64_t T = shape.height, M = shape.width, C = shape.channels;
    const std::int64_t rows = (T + 2 - 3) / 2 + 1, columns = (M + 1 - 3) / 2 + 1;
    std::vector<double> y(static_cast<std::size_t>(rows * columns * conv.out));
    for (std::int64_t t = 0; t < rows; ++t) {
        for (std::int64_t f = 0; f < columns; ++f) {
            for (int o = 0; o < conv.out; ++o) {
                double sum = conv.bias.values[static_cast<std::size_t>(o)];
                for (std::int64_t i = 0; i < 3; ++i) {
                    const std::int64_t row = 2 * t + i - 2;  // two padding rows before
                    for (std::int64_t j = 0; j < 3; ++j) {
                        const std::int64_t column = 2 * f + j;  // none before, one after
                        if (row < 0 || row >= T || column >= M) {
                            continue;
                        }
                        for (std::int64_t c = 0; c < C; ++c) {
                            sum += conv.weight.values[static_cast<std::size_t>(
                                       ((o * C + c) * 3 + i) * 3 + j)] *
                                   x[static_cast<std::size_t>((row * M + column) * C + c)];
                        }
                    }
                }
                y[static_cast<std::size_t>((t * columns + f) * conv.out + o)] = sum;
            }
        }
    }
    shape = {1, rows, columns, conv.out};
    return y;
}

// The encoder in double from a log-mel [T][mel bins][channels]: the normalized latent [T'][Z M'].
std::vector<double> encode_exact(const Model& model, const std::vector<double>& mel,
                                 std::int64_t frames) {
    const AudioEncoderConfig& config = model.config;
    const double eps = config.pixel_norm_eps;
    VolumeShape shape{1, frames, config.mel_bins, config.in_channels};
    const auto conv3 = [&](const Conv& conv, const std::vector<double>& in, VolumeShape& at,
                           bool normalize) {
        std::vector<double> y =
            test::conv2d_exact(test::conv_input(in, at, normalize, eps), at, conv.weight.values,
                               conv.bias.values, conv.out, true);
        at.channels = conv.out;
        return y;
    };
    std::vector<double> x = conv3(model.convs.front(), mel, shape, false);
    for (const Model::Step& step : model.steps) {
        if (step.kind == Model::Step::Kind::downsample) {
            x = downsample_exact(model.convs[step.conv], x, shape);
            continue;
        }
        const std::vector<double> residual =
            step.shortcut >= 0
                ? pointwise(model.convs[static_cast<std::size_t>(step.shortcut)], x, shape)
                : x;
        VolumeShape inner = shape;
        const std::vector<double> h = conv3(model.convs[step.conv], x, inner, true);
        std::vector<double> y = conv3(model.convs[step.conv + 1], h, inner, true);
        for (std::size_t index = 0; index < y.size(); ++index) {
            y[index] += residual[index];
        }
        x = std::move(y);
        shape = inner;
    }
    const std::vector<double> z = conv3(model.convs.back(), x, shape, true);
    // The means, conv_out's first Z channels, by feature c M' + m of each latent frame.
    const std::int64_t Z = config.latent_channels, M = shape.width;
    std::vector<double> latent(static_cast<std::size_t>(shape.height * Z * M));
    for (std::int64_t t = 0; t < shape.height; ++t) {
        for (std::int64_t c = 0; c < Z; ++c) {
            for (std::int64_t m = 0; m < M; ++m) {
                const auto feature = static_cast<std::size_t>(c * M + m);
                latent[static_cast<std::size_t>(t * Z * M) + feature] =
                    (z[static_cast<std::size_t>((t * M + m) * 2 * Z + c)] -
                     model.mean_of_means.values[feature]) /
                    model.std_of_means.values[feature];
            }
        }
    }
    return latent;
}

// `frames` x `channels` of tones and noise at `rate`, each channel its own.
std::vector<float> waveform(std::int64_t frames, int channels, int rate, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::vector<float> samples(static_cast<std::size_t>(frames * channels));
    for (std::int64_t n = 0; n < frames; ++n) {
        const double time = static_cast<double>(n) / rate;
        for (int c = 0; c < channels; ++c) {
            const double value = 0.5 * std::sin(2.0 * M_PI * (180.0 + 270.0 * c) * time) *
                                     (1.0 + std::sin(2.0 * M_PI * 3.0 * time)) / 2.0 +
                                 0.1 * std::sin(2.0 * M_PI * (2500.0 + 900.0 * c) * time) +
                                 normal(generator);
            samples[static_cast<std::size_t>(n * channels + c)] = static_cast<float>(value);
        }
    }
    return samples;
}

// The CPU's log-mel of `samples`, resampled to the encoder's rate first.
std::vector<double> mel_exact(const AudioEncoderConfig& config, const std::vector<float>& samples,
                              int channels, int rate, std::int64_t& mel_frames) {
    std::vector<double> x(samples.begin(), samples.end());
    std::int64_t frames = static_cast<std::int64_t>(samples.size()) / channels;
    if (rate != config.sample_rate) {
        x = test::resample_exact(x, frames, channels, rate, config.sample_rate);
        frames = static_cast<std::int64_t>(x.size()) / channels;
    }
    mel_frames = config.mel_frames(frames);
    const std::vector<double> bank = test::mel_filterbank_exact(
        config.sample_rate, config.n_fft, config.mel_bins, config.f_min, config.f_max);
    return test::log_mel_exact(x, frames, channels, config.in_channels, config.n_fft, config.hop,
                               bank, config.mel_bins, config.log_floor);
}

std::vector<std::uint16_t> encode(runtime::Gpu& gpu, AudioEncoder& encoder,
                                  const std::vector<float>& samples, int channels, int rate,
                                  const ltx2::AudioFrontEndOutputs& front_end = {}) {
    const AudioEncoderConfig& config = encoder.config();
    const std::int64_t frames = static_cast<std::int64_t>(samples.size()) / channels;
    const std::int64_t latent_frames =
        config.latent_frames(config.mel_frames(config.resampled_frames(frames, rate)));
    Buffer input = test::upload(gpu, samples, "waveform");
    Buffer latent = test::nan_buffer(
        gpu, static_cast<std::size_t>(latent_frames * config.latent_features()), "latent");
    encoder.encode(runtime::view(input, DType::f32, {frames, channels}), rate,
                   runtime::view(latent, DType::f16, {latent_frames, config.latent_features()}),
                   front_end);
    const auto bits = latent.bytes().values<std::uint16_t>();
    return {bits.begin(), bits.begin() + latent_frames * config.latent_features()};
}

// The encode of `samples` against the CPU's: within 1/64 of the latent's RMS and 1/32 of its
// largest value. The FP16 Winograd rounding of the 14 convolutions and the log-mel's rounding to
// FP16 measure 0.5% of each here; a misrouted block, shortcut, downsampling phase or feature is
// wrong by the latent's own size.
void check_encode(runtime::Gpu& gpu, AudioEncoder& encoder, const Model& model,
                  const std::vector<float>& samples, int channels, int rate, const char* name) {
    const std::vector<std::uint16_t> bits = encode(gpu, encoder, samples, channels, rate);
    std::int64_t mel_frames = 0;
    const std::vector<double> mel = mel_exact(model.config, samples, channels, rate, mel_frames);
    const std::vector<double> exact = encode_exact(model, mel, mel_frames);
    KINOMTL_EXPECT(bits.size() == exact.size(), std::string(name) + ": the latent's size");
    const test::Deviation error =
        test::measure(runtime::HostBytes(std::as_bytes(std::span(bits))), exact);
    std::print(
        "audio encoder, {}: {:d} mel frames -> {:d} latent frames: max |error| {:.3g} of max "
        "|exact| {:.3g} ({:.3g}), rms error {:.3g} of rms {:.3g} ({:.3g})\n",
        name, static_cast<long long>(mel_frames),
        static_cast<long long>(model.config.latent_frames(mel_frames)), error.max_abs,
        error.max_ref, error.max_abs / error.max_ref, error.rms, error.ref_rms,
        error.rms / error.ref_rms);
    KINOMTL_EXPECT(error.finite, std::string(name) + ": the latent is not finite");
    KINOMTL_EXPECT(error.rms <= error.ref_rms / 64, std::string(name) + ": the RMS error");
    KINOMTL_EXPECT(error.max_abs <= error.max_ref / 32, std::string(name) + ": the largest error");
}

void check_refusals(runtime::Gpu& gpu, const std::filesystem::path& directory, const Model& model,
                    AudioEncoder& encoder) {
    const AudioEncoderConfig& config = model.config;
    // 512 samples at 16 kHz, 1535 at 48 kHz, are too few for the reflection; 513 are enough.
    const std::vector<float> short_audio(2 * 1536, 0.25f);
    Buffer input = test::upload(gpu, short_audio, "short waveform");
    Buffer latent = test::shared(gpu, 1024, "latent");
    const auto try_encode = [&](std::int64_t frames, int channels, int rate) {
        const std::int64_t latent_frames =
            config.latent_frames(config.mel_frames(config.resampled_frames(frames, rate)));
        encoder.encode(
            runtime::view(input, DType::f32, {frames, channels}), rate,
            runtime::view(latent, DType::f16, {latent_frames, config.latent_features()}));
    };
    test::expect_refused([&] { try_encode(512, 2, 16000); }, "512 samples at 16 kHz",
                         "fewer than the 513");
    test::expect_refused([&] { try_encode(1536, 1, 48000); }, "1536 samples at 48 kHz",
                         "fewer than the 513");
    try_encode(513, 2, 16000);
    test::expect_refused(
        [&] {
            encoder.encode(runtime::view(input, DType::f32, {1000, 3}), 16000,
                           runtime::view(latent, DType::f16, {2, config.latent_features()}));
        },
        "three channels");
    test::expect_refused(
        [&] {
            encoder.encode(runtime::view(input, DType::f32, {1000, 2}), 16000,
                           runtime::view(latent, DType::f16, {3, config.latent_features()}));
        },
        "a latent of the wrong frames");

    // The file: a misshapen tensor, a missing one and an unexpected one, each refused when bound.
    const auto refuses = [&](const Model& changed, const std::vector<runtime::TensorData>& extra,
                             const char* what, const char* saying) {
        const std::filesystem::path path = directory / (std::string(what) + ".safetensors");
        write_checkpoint(path, changed, extra);
        test::expect_refused(
            [&] {
                const runtime::SafetensorsFile file(path);
                AudioEncoder refused(gpu, file, config, {});
            },
            what, saying);
    };
    Model misshapen = model;
    misshapen.convs[1].in = 4;  // down.0.block.0.conv1 reads 4 channels, not 8
    misshapen.convs[1].weight.bits.resize(misshapen.convs[1].weight.bits.size() / 2);
    refuses(misshapen, {}, "misshapen", "is BF16 [8, 4, 3, 3], not [8, 8, 3, 3]");
    Model missing = model;
    missing.convs.erase(missing.convs.begin() + 3);  // down.0.downsample.conv
    refuses(missing, {}, "missing", "down.0.downsample.conv.weight");
    static const std::vector<std::uint16_t> stray(8, 0x3F80);
    refuses(model,
            {{"audio_vae.encoder.mid.attn_1.q.weight", DType::bf16, {8}, test::as_bytes(stray)}},
            "unexpected", "does not use, such as audio_vae.encoder.mid.attn_1.q.weight");
}

// The output convolution's bias past FP16's range, as an overflowing encoder's: the encode refuses
// the latent.
void check_overflow(runtime::Gpu& gpu, const std::filesystem::path& directory, const Model& model,
                    const std::vector<float>& samples) {
    Model loud = model;
    test::fill_bf16(loud.convs.back().bias, 1.0e6f);
    const std::filesystem::path path = directory / "loud_audio_vae.safetensors";
    write_checkpoint(path, loud);
    const runtime::SafetensorsFile file(path);
    AudioEncoder encoder(gpu, file, loud.config, {});
    test::expect_refused([&] { (void)encode(gpu, encoder, samples, 2, 16000); },
                         "a latent past FP16's range", "the latent is not finite");
}

}  // namespace

int main() {
    return kinomtl::test::run("audio_encoder", [] {
        runtime::Gpu gpu;
        const test::TemporaryDirectory directory;
        const AudioEncoderConfig config = small_config();
        KINOMTL_EXPECT(config.latent_bins() == 4 && config.latent_features() == 16 &&
                           config.mel_frames(4321) == 28 && config.latent_frames(28) == 7 &&
                           config.latent_frames(29) == 8 &&
                           config.resampled_frames(4321, 16000) == 4321 &&
                           config.resampled_frames(14400, 48000) == 4800,
                       "the small encoder's counts: 16 kHz samples, mel and latent frames");
        const Model model = make_model(config, 11);
        const std::filesystem::path path = directory.path / "audio_vae.safetensors";
        write_checkpoint(path, model);
        const runtime::SafetensorsFile file(path);

        // The configuration the file holds is the small one, with LTX's front end, as the
        // checkpoint's audio VAE config and its preprocessing give it: 16 kHz, n_fft 1024, hop
        // 160, slaney bands from 0 to 8 kHz, a log floor of 1e-5, and resampling by a sinc of 6
        // zero crossings at a rolloff of 0.99.
        const AudioEncoderConfig read = AudioEncoderConfig::ltx(file);
        KINOMTL_EXPECT(read.in_channels == 2 && read.base_channels == 8 &&
                           read.channel_multipliers == std::vector<int>({1, 2, 4}) &&
                           read.res_blocks == 1 && read.latent_channels == 4 && read.mel_bins == 16,
                       "the configuration read from the file");
        const AudioEncoderConfig ltx = AudioEncoderConfig::ltx();
        KINOMTL_EXPECT(
            ltx.sample_rate == 16000 && ltx.n_fft == 1024 && ltx.hop == 160 && ltx.f_min == 0.0 &&
                ltx.f_max == 8000.0 && ltx.log_floor == 1e-5f && ltx.resampling.width == 6 &&
                ltx.resampling.rolloff == 0.99 && ltx.mel_bins == 64 && ltx.base_channels == 128 &&
                ltx.latent_features() == 128 && ltx.pixel_norm_eps == 1e-6f &&
                read.n_fft == ltx.n_fft && read.hop == ltx.hop && read.log_floor == ltx.log_floor,
            "LTX's audio encoder and front end");

        AudioEncoder encoder(gpu, file, config, {});
        const std::uint64_t built = runtime::pipeline_builds();

        // 4500 samples at 16 kHz: 29 mel frames, halved to 15, then 8 latent frames, so both
        // downsamplings keep a last row of their own.
        const std::vector<float> stereo = waveform(4500, 2, 16000, 5);
        const std::vector<std::uint16_t> first = encode(gpu, encoder, stereo, 2, 16000);
        KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                       "an encode builds no pipeline, " +
                           std::to_string(runtime::pipeline_builds() - built) + " built");
        KINOMTL_EXPECT(first == encode(gpu, encoder, stereo, 2, 16000),
                       "two encodes of one build differ");
        check_encode(gpu, encoder, model, stereo, 2, 16000, "16 kHz stereo");
        check_encode(gpu, encoder, model, waveform(14400, 2, 48000, 6), 2, 48000,
                     "48 kHz stereo, resampled");
        check_encode(gpu, encoder, model, waveform(4100, 1, 16000, 7), 1, 16000, "16 kHz mono");

        // The front end's outputs: 16 kHz audio is its own resampling, and the log-mel it writes,
        // given back, encodes to the same bits.
        const std::int64_t mel_frames = config.mel_frames(4500);
        Buffer resampled = test::shared(gpu, stereo.size() * 4, "resampled");
        Buffer mel = test::shared(
            gpu, static_cast<std::size_t>(mel_frames * config.mel_bins * 2) * 4, "mel");
        const TensorView resampled_view = runtime::view(resampled, DType::f32, {4500, 2});
        const TensorView mel_view =
            runtime::view(mel, DType::f32, {mel_frames, config.mel_bins, 2});
        const std::vector<std::uint16_t> again =
            encode(gpu, encoder, stereo, 2, 16000, {&resampled_view, &mel_view});
        KINOMTL_EXPECT(again == first, "the front end's outputs change the latent");
        const auto copied = resampled.bytes().values<float>();
        KINOMTL_EXPECT(std::vector<float>(
                           copied.begin(),
                           copied.begin() + static_cast<std::ptrdiff_t>(stereo.size())) == stereo,
                       "16 kHz audio is not its own resampling");
        const std::int64_t latent_frames = config.latent_frames(mel_frames);
        Buffer given = test::nan_buffer(
            gpu, static_cast<std::size_t>(latent_frames * config.latent_features()), "latent");
        encoder.encode_mel(
            mel_view, runtime::view(given, DType::f16, {latent_frames, config.latent_features()}));
        const auto given_bits = given.bytes().values<std::uint16_t>();
        KINOMTL_EXPECT(std::vector<std::uint16_t>(
                           given_bits.begin(),
                           given_bits.begin() + static_cast<std::ptrdiff_t>(first.size())) == first,
                       "the front end's log-mel, given back, encodes to other bits");

        check_refusals(gpu, directory.path, model, encoder);
        check_overflow(gpu, directory.path, model, stereo);
    });
}
