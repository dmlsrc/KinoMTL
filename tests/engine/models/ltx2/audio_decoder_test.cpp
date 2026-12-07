// LTX's audio VAE decoder on a small configuration of its structure (two levels: residual blocks
// with PixelNorm and SiLU, a width-changing block's 1x1 shortcut, one causal upsampler), with
// synthetic BF16 weights in a file keyed as LTX's ("audio_vae.decoder.", an encoder tensor among
// them, the patchified latent statistics), against the same decoder computed in double on the
// CPU: denormalization by (channel, mel bin) feature, causal 3x3 convolutions, the upsampler
// (nearest 2x, causal convolution, first row dropped), and the output mel [T, bins, channels]. Two
// runs of one build give the same bits, and so does the latent stored token-major, as the
// transformer leaves it. An output convolution whose bias passes FP16's range, as an
// overflowing decoder's would, is refused as a mel that is not finite.
#include "engine/models/ltx2/audio_decoder.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "tests/engine/kernels/winograd_reference.hpp"
#include "tests/engine/models/ltx2/upsampler_reference.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using kernels::VolumeShape;
using ltx2::AudioDecoder;
using ltx2::AudioDecoderConfig;
using runtime::DType;
using test::Stored;

AudioDecoderConfig small_config() {
    AudioDecoderConfig config;
    config.latent_channels = 8;
    config.base_channels = 16;
    config.out_channels = 2;
    config.channel_multipliers = {1, 2};
    config.res_blocks = 1;
    config.latent_bins = 5;
    return config;
}

struct Conv {
    std::string key;
    int in;
    int out;
    int size;  // 3, or 1 for a shortcut
    Stored weight;
    Stored bias;
};

// The decoder's graph: conv_in, two middle blocks, then per level from the last, res_blocks + 1
// blocks (the first may change width, with a 1x1 shortcut) and an upsampler on every level but the
// first, then PixelNorm, SiLU and conv_out.
struct Model {
    struct Step {
        enum class Kind { block, upsample } kind;
        std::size_t conv;
        int shortcut = -1;
    };
    AudioDecoderConfig config;
    std::vector<Conv> convs;
    std::vector<Step> steps;
    Stored mean_of_means;
    Stored std_of_means;
};

Model make_model(const AudioDecoderConfig& config, std::uint64_t seed) {
    Model model;
    model.config = config;
    const auto add = [&](const std::string& key, int in, int out, int size) {
        test::ConvWeights w = test::conv_weights(in, out, size * size, seed);
        model.convs.push_back({key, in, out, size, std::move(w.weight), std::move(w.bias)});
        return model.convs.size() - 1;
    };
    const auto block = [&](const std::string& key, int in, int out) {
        Model::Step step{Model::Step::Kind::block, add(key + ".conv1.conv", in, out, 3)};
        add(key + ".conv2.conv", out, out, 3);
        if (in != out) {
            step.shortcut = static_cast<int>(add(key + ".nin_shortcut.conv", in, out, 1));
        }
        model.steps.push_back(step);
    };
    int channels = config.bottleneck_channels();
    add("conv_in.conv", config.latent_channels, channels, 3);
    block("mid.block_1", channels, channels);
    block("mid.block_2", channels, channels);
    for (int level = config.levels() - 1; level >= 0; --level) {
        const int out =
            config.base_channels * config.channel_multipliers[static_cast<std::size_t>(level)];
        for (int b = 0; b <= config.res_blocks; ++b) {
            block("up." + std::to_string(level) + ".block." + std::to_string(b), channels, out);
            channels = out;
        }
        if (level != 0) {
            model.steps.push_back({Model::Step::Kind::upsample,
                                   add("up." + std::to_string(level) + ".upsample.conv.conv",
                                       channels, channels, 3)});
        }
    }
    add("conv_out.conv", channels, config.out_channels, 3);
    const auto features = static_cast<std::size_t>(config.latent_channels * config.latent_bins);
    auto [means, spreads] = test::latent_statistics(features, seed);
    model.mean_of_means = std::move(means);
    model.std_of_means = std::move(spreads);
    return model;
}

void write_checkpoint(const std::filesystem::path& path, const Model& model) {
    std::vector<runtime::TensorData> tensors;
    for (const Conv& conv : model.convs) {
        tensors.push_back({"audio_vae.decoder." + conv.key + ".weight",
                           DType::bf16,
                           {conv.out, conv.in, conv.size, conv.size},
                           test::as_bytes(conv.weight.bits)});
        tensors.push_back({"audio_vae.decoder." + conv.key + ".bias",
                           DType::bf16,
                           {conv.out},
                           test::as_bytes(conv.bias.bits)});
    }
    static const std::vector<std::uint16_t> encoder(256, 0x3F80);
    tensors.push_back(
        {"audio_vae.encoder.conv_in.conv.weight", DType::bf16, {256}, test::as_bytes(encoder)});
    test::add_statistics(
        tensors, "audio_vae.",
        static_cast<std::int64_t>(model.config.latent_channels) * model.config.latent_bins,
        model.mean_of_means, model.std_of_means);
    runtime::write_safetensors(path, nullptr, tensors);
}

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

std::vector<double> decode_exact(const Model& model, const std::vector<double>& latent,
                                 std::int64_t frames) {
    const AudioDecoderConfig& config = model.config;
    const double eps = config.pixel_norm_eps;
    const std::int64_t C = config.latent_channels, M = config.latent_bins;
    VolumeShape shape{1, frames, M, C};
    std::vector<double> x(static_cast<std::size_t>(shape.elements()));
    for (std::int64_t c = 0; c < C; ++c) {
        for (std::int64_t t = 0; t < frames; ++t) {
            for (std::int64_t m = 0; m < M; ++m) {
                const auto feature = static_cast<std::size_t>(c * M + m);
                x[static_cast<std::size_t>((t * M + m) * C + c)] =
                    latent[static_cast<std::size_t>((c * frames + t) * M + m)] *
                        model.std_of_means.values[feature] +
                    model.mean_of_means.values[feature];
            }
        }
    }
    const auto conv3 = [&](const Conv& conv, const std::vector<double>& in, VolumeShape& at,
                           bool normalize) {
        std::vector<double> y =
            test::conv2d_exact(test::conv_input(in, at, normalize, eps), at, conv.weight.values,
                               conv.bias.values, conv.out, true);
        at.channels = conv.out;
        return y;
    };
    x = conv3(model.convs.front(), x, shape, false);
    for (const Model::Step& step : model.steps) {
        if (step.kind == Model::Step::Kind::upsample) {
            const Conv& conv = model.convs[step.conv];
            x = test::causal_upsample_exact(x, shape, conv.weight.values, conv.bias.values,
                                            conv.out);
            shape = {shape.frames, 2 * shape.height - 1, 2 * shape.width, conv.out};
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
    return conv3(model.convs.back(), x, shape, true);
}

// The output convolution's bias past FP16's range: the decode refuses the mel.
void check_overflow(runtime::Gpu& gpu, const std::filesystem::path& directory, const Model& model) {
    Model loud = model;
    test::fill_bf16(loud.convs.back().bias, 1.0e6f);
    const std::filesystem::path path = directory / "loud_audio_vae.safetensors";
    write_checkpoint(path, loud);
    const AudioDecoderConfig& config = loud.config;
    constexpr std::int64_t kFrames = 9;
    const std::int64_t C = config.latent_channels, M = config.latent_bins;
    const Stored latent =
        test::normal_values(static_cast<std::size_t>(C * kFrames * M), 1.0f, DType::bf16, 5);
    runtime::Buffer latent_buffer = gpu.new_buffer(latent.bits.size() * 2, runtime::Storage::shared,
                                                   runtime::Residency::activations, "audio latent");
    latent_buffer.bytes().copy_from(
        std::as_bytes(std::span(latent.bits)).first(latent.bits.size() * 2));
    const std::int64_t mel_frames = config.mel_frames(kFrames);
    runtime::Buffer mel = gpu.new_buffer(
        static_cast<std::size_t>(mel_frames * config.mel_bins() * config.out_channels) * 2,
        runtime::Storage::shared, runtime::Residency::activations, "mel");
    std::string refusal;
    try {
        const runtime::SafetensorsFile file(path);
        AudioDecoder decoder(gpu, file, config, {});
        const std::uint64_t built = runtime::pipeline_builds();
        decoder.decode(runtime::view(latent_buffer, DType::bf16, {C, kFrames, M}),
                       runtime::view(mel, DType::f16,
                                     {1, mel_frames, config.mel_bins(), config.out_channels}));
        KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                       "a decode builds no pipeline, " +
                           std::to_string(runtime::pipeline_builds() - built) + " built");
    } catch (const Error& error) {
        refusal = error.what();
    }
    KINOMTL_EXPECT(refusal.contains("the mel is not finite"),
                   "an output past FP16's range is refused: " + refusal);
}

}  // namespace

int main() {
    return kinomtl::test::run("audio_decoder", [] {
        runtime::Gpu gpu;
        const test::TemporaryDirectory directory;
        const AudioDecoderConfig config = small_config();
        const Model model = make_model(config, 11);
        const std::filesystem::path path = directory.path / "audio_vae.safetensors";
        write_checkpoint(path, model);
        const runtime::SafetensorsFile file(path);
        AudioDecoder decoder(gpu, file, config, {});

        constexpr std::int64_t kFrames = 9;
        const std::int64_t mel_frames = config.mel_frames(kFrames);
        KINOMTL_EXPECT(mel_frames == 2 * kFrames - 1 && config.mel_bins() == 10,
                       "the small decoder's mel is not [17, 10, 2]");
        const Stored latent = test::normal_values(
            static_cast<std::size_t>(config.latent_channels * kFrames * config.latent_bins), 1.0f,
            DType::bf16, 5);
        runtime::Buffer latent_buffer =
            gpu.new_buffer(latent.bits.size() * 2, runtime::Storage::shared,
                           runtime::Residency::activations, "audio latent");
        latent_buffer.bytes().copy_from(
            std::as_bytes(std::span(latent.bits)).first(latent.bits.size() * 2));
        const VolumeShape mel_shape{1, mel_frames, config.mel_bins(), config.out_channels};
        std::vector<std::uint16_t> runs[2];
        for (std::vector<std::uint16_t>& bits : runs) {
            runtime::Buffer mel =
                gpu.new_buffer(static_cast<std::size_t>(mel_shape.elements()) * 2,
                               runtime::Storage::shared, runtime::Residency::activations, "mel");
            decoder.decode(runtime::view(latent_buffer, DType::bf16,
                                         {config.latent_channels, kFrames, config.latent_bins}),
                           runtime::view(mel, DType::f16,
                                         {1, mel_frames, config.mel_bins(), config.out_channels}));
            const auto data = mel.bytes().values<std::uint16_t>();
            bits.assign(data.begin(), data.begin() + mel_shape.elements());
        }
        const std::vector<double> exact = decode_exact(model, latent.values, kFrames);
        const test::Deviation error =
            test::measure(runtime::HostBytes(std::as_bytes(std::span(runs[0]))), exact);
        std::print(
            "audio decoder: {:d} latent frames -> {}: max |error| {:.3g} of max |exact| {:.3g} "
            "({:.3g}), rms error {:.3g} of rms {:.3g} ({:.3g})\n",
            static_cast<long long>(kFrames), mel_shape.describe().c_str(), error.max_abs,
            error.max_ref, error.max_abs / error.max_ref, error.rms, error.ref_rms,
            error.rms / error.ref_rms);
        // FP16 Winograd rounding over the decoder's 13 convolutions measures 1.7% of the mel's
        // RMS here; a misrouted block, shortcut, phase or row is wrong by the mel's size.
        KINOMTL_EXPECT(error.finite, "audio decoder: the mel is not finite");
        KINOMTL_EXPECT(error.rms <= error.ref_rms / 16,
                       "audio decoder: the RMS error is too large");
        KINOMTL_EXPECT(error.max_abs <= error.max_ref / 8,
                       "audio decoder: the largest error is too large");
        KINOMTL_EXPECT(runs[0] == runs[1], "audio decoder: two decodes differ");

        // The latent stored token-major [T, C * M], as the transformer leaves it, decodes to the
        // same bits.
        std::vector<std::uint16_t> tokens(latent.bits.size());
        const std::int64_t C = config.latent_channels, M = config.latent_bins;
        for (std::int64_t c = 0; c < C; ++c) {
            for (std::int64_t t = 0; t < kFrames; ++t) {
                for (std::int64_t m = 0; m < M; ++m) {
                    tokens[static_cast<std::size_t>((t * C + c) * M + m)] =
                        latent.bits[static_cast<std::size_t>((c * kFrames + t) * M + m)];
                }
            }
        }
        runtime::Buffer token_buffer =
            gpu.new_buffer(tokens.size() * 2, runtime::Storage::shared,
                           runtime::Residency::activations, "token audio latent");
        token_buffer.bytes().copy_from(std::as_bytes(std::span(tokens)).first(tokens.size() * 2));
        runtime::Buffer mel =
            gpu.new_buffer(static_cast<std::size_t>(mel_shape.elements()) * 2,
                           runtime::Storage::shared, runtime::Residency::activations, "token mel");
        decoder.decode(ltx2::audio_channels_first_view(
                           runtime::view(token_buffer, DType::bf16, {kFrames, C * M}), C, M),
                       runtime::view(mel, DType::f16,
                                     {1, mel_frames, config.mel_bins(), config.out_channels}));
        KINOMTL_EXPECT(
            std::ranges::equal(mel.bytes().read().first(runs[0].size() * 2),
                               std::as_bytes(std::span(runs[0])).first(runs[0].size() * 2)),
            "audio decoder: the token-major latent decodes to other bits");
        check_overflow(gpu, directory.path, model);
    });
}
