// LTX's vocoder with bandwidth extension on a small configuration of its structure (two BigVGAN
// generators of two and three stages, three AMP blocks each of kernels 3, 7 and 11 and dilations
// 1, 3 and 5, a causal STFT and mel projection between them, the 3x skip mix), with synthetic BF16
// weights in a file keyed as LTX's, against the same vocoder computed in double on the CPU from
// the same FP16 mel: in FP32, and in FP16 within a looser bound. Two runs of one build give the
// same bits. An infinite mel value is refused: the waveform is not finite.
#include "engine/models/ltx2/kernels/vocoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <numbers>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "engine/models/ltx2/vocoder.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/layers/conv1d_reference.hpp"
#include "tests/engine/models/ltx2/vocoder_reference.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using ltx2::Vocoder;
using ltx2::VocoderConfig;
using ltx2::VocoderGeneratorConfig;
using runtime::DType;
using test::Stored;

VocoderConfig small_config() {
    VocoderConfig config;
    config.mel_bins = 4;
    config.n_fft = 16;
    config.hop = 4;
    config.base.in_channels = 8;
    config.base.initial_channels = 16;
    config.base.upsample_rates = {2, 2};
    config.base.upsample_kernels = {4, 4};
    config.base.clip_output = true;
    config.extension.in_channels = 8;
    config.extension.initial_channels = 16;
    config.extension.upsample_rates = {3, 2, 2};
    config.extension.upsample_kernels = {5, 4, 4};
    config.extension.clip_output = false;
    return config;
}

// Every tensor the vocoder reads, by name, stored as BF16, and the values the CPU computes with.
struct Weights {
    std::map<std::string, std::pair<std::vector<std::int64_t>, Stored>> tensors;
    std::uint64_t seed = 21;

    const Stored& add(const std::string& name, std::vector<std::int64_t> shape, float stddev,
                      bool positive = false) {
        std::size_t count = 1;
        for (const std::int64_t extent : shape) {
            count *= static_cast<std::size_t>(extent);
        }
        Stored stored = test::normal_values(count, stddev, DType::bf16, seed++);
        if (positive) {
            for (std::size_t i = 0; i < count; ++i) {
                stored.bits[i] = test::to_bf16(static_cast<float>(std::fabs(stored.values[i])));
                stored.values[i] = test::from_bf16(stored.bits[i]);
            }
        }
        return tensors.emplace(name, std::make_pair(std::move(shape), std::move(stored)))
            .first->second.second;
    }
    // A 12-tap Hann window summing to `sum`, as a filter of BigVGAN's shape [1, 1, 12].
    void add_filter(const std::string& name, double sum) {
        Stored stored;
        double total = 0.0;
        std::vector<double> taps(12);
        for (int k = 0; k < 12; ++k) {
            taps[static_cast<std::size_t>(k)] =
                0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * (k + 0.5) / 12);
            total += taps[static_cast<std::size_t>(k)];
        }
        for (double tap : taps) {
            stored.bits.push_back(test::to_bf16(static_cast<float>(tap * sum / total)));
            stored.values.push_back(test::from_bf16(stored.bits.back()));
        }
        tensors.emplace(name,
                        std::make_pair(std::vector<std::int64_t>{1, 1, 12}, std::move(stored)));
    }
    const std::vector<double>& values(const std::string& name) const {
        return tensors.at(name).second.values;
    }
};

void add_activation(Weights& w, const std::string& key, std::int64_t channels) {
    w.add(key + ".act.alpha", {channels}, 0.3f);
    w.add(key + ".act.beta", {channels}, 0.3f);
    // The upsampler's taps of each parity sum to about 1/2, so its output, doubled, follows the
    // input; the low-pass filter's sum to 1.
    w.add_filter(key + ".upsample.filter", 1.0);
    w.add_filter(key + ".downsample.lowpass.filter", 1.0);
}

void add_generator(Weights& w, const VocoderGeneratorConfig& c, const std::string& key) {
    w.add(key + ".conv_pre.weight", {c.initial_channels, c.in_channels, 7},
          static_cast<float>(1.0 / std::sqrt(7.0 * c.in_channels)));
    w.add(key + ".conv_pre.bias", {c.initial_channels}, 0.1f);
    std::int64_t channels = c.initial_channels;
    for (std::size_t stage = 0; stage < c.upsample_rates.size(); ++stage) {
        const int k = c.upsample_kernels[stage];
        const int s = c.upsample_rates[stage];
        w.add(key + ".ups." + std::to_string(stage) + ".weight", {channels, channels / 2, k},
              static_cast<float>(1.0 / std::sqrt(channels * static_cast<double>(k) / s)));
        w.add(key + ".ups." + std::to_string(stage) + ".bias", {channels / 2}, 0.1f);
        channels /= 2;
        for (std::size_t block = 0; block < c.block_kernels.size(); ++block) {
            const int kb = c.block_kernels[block];
            const std::string b =
                key + ".resblocks." + std::to_string(stage * c.block_kernels.size() + block);
            for (std::size_t d = 0; d < c.dilations.size(); ++d) {
                const std::string i = "." + std::to_string(d);
                const auto stddev =
                    static_cast<float>(0.5 / std::sqrt(kb * static_cast<double>(channels)));
                w.add(b + ".convs1" + i + ".weight", {channels, channels, kb}, stddev);
                w.add(b + ".convs1" + i + ".bias", {channels}, 0.05f);
                w.add(b + ".convs2" + i + ".weight", {channels, channels, kb}, stddev);
                w.add(b + ".convs2" + i + ".bias", {channels}, 0.05f);
                add_activation(w, b + ".acts1" + i, channels);
                add_activation(w, b + ".acts2" + i, channels);
            }
        }
    }
    add_activation(w, key + ".act_post", channels);
    w.add(key + ".conv_post.weight", {2, channels, 7},
          static_cast<float>(1.0 / std::sqrt(7.0 * channels)));
}

Weights make_weights(const VocoderConfig& config) {
    Weights w;
    add_generator(w, config.base, "vocoder.vocoder");
    add_generator(w, config.extension, "vocoder.bwe_generator");
    const std::int64_t bins = config.n_fft / 2 + 1;
    w.add("vocoder.mel_stft.stft_fn.forward_basis", {2 * bins, 1, config.n_fft}, 0.25f);
    w.add("vocoder.mel_stft.stft_fn.inverse_basis", {2 * bins, 1, config.n_fft}, 0.25f);
    w.add("vocoder.mel_stft.mel_basis", {config.mel_bins, bins}, 0.3f, true);
    return w;
}

void write_checkpoint(const std::filesystem::path& path, const Weights& w) {
    std::vector<runtime::TensorData> tensors;
    for (const auto& [name, entry] : w.tensors) {
        tensors.push_back({name, DType::bf16, entry.first, test::as_bytes(entry.second.bits)});
    }
    runtime::write_safetensors(path, nullptr, tensors);
}

// The vocoder in double.
struct Exact {
    const VocoderConfig& config;
    const Weights& w;

    std::vector<double> snake(const std::vector<double>& x, std::int64_t length,
                              std::int64_t channels, const std::string& key) const {
        std::array<double, 12> up{}, down{};
        const std::vector<double>& u = w.values(key + ".upsample.filter");
        const std::vector<double>& d = w.values(key + ".downsample.lowpass.filter");
        std::copy(u.begin(), u.end(), up.begin());
        std::copy(d.begin(), d.end(), down.begin());
        std::vector<double> alpha, beta;
        for (const double value : w.values(key + ".act.alpha")) {
            alpha.push_back(std::exp(value));
        }
        for (const double value : w.values(key + ".act.beta")) {
            beta.push_back(std::exp(value) + 1e-9);
        }
        return test::snake_exact(x, length, channels, up, down, alpha, beta);
    }

    std::vector<double> conv(const std::vector<double>& x, std::int64_t length, std::int64_t in,
                             const std::string& key, std::int64_t out, std::int64_t k, int dilation,
                             bool bias) const {
        return test::conv1d_exact(x, length, in, w.values(key + ".weight"), out, k, dilation,
                                  bias ? &w.values(key + ".bias") : nullptr)
            .value;
    }

    std::vector<double> generator(const VocoderGeneratorConfig& c, const std::string& key,
                                  std::vector<double> x, std::int64_t& length) const {
        std::int64_t channels = c.initial_channels;
        x = conv(x, length, c.in_channels, key + ".conv_pre", channels, 7, 1, true);
        for (std::size_t stage = 0; stage < c.upsample_rates.size(); ++stage) {
            const int s = c.upsample_rates[stage];
            const int k = c.upsample_kernels[stage];
            const std::string up = key + ".ups." + std::to_string(stage);
            x = test::conv_transpose1d_exact(x, length, channels, w.values(up + ".weight"),
                                             channels / 2, k, s, (k - s) / 2,
                                             &w.values(up + ".bias"))
                    .value;
            length *= s;
            channels /= 2;
            std::vector<double> sum(x.size(), 0.0);
            for (std::size_t block = 0; block < c.block_kernels.size(); ++block) {
                const int kb = c.block_kernels[block];
                const std::string b =
                    key + ".resblocks." + std::to_string(stage * c.block_kernels.size() + block);
                std::vector<double> state = x;
                for (std::size_t d = 0; d < c.dilations.size(); ++d) {
                    const std::string i = "." + std::to_string(d);
                    std::vector<double> t = snake(state, length, channels, b + ".acts1" + i);
                    t = conv(t, length, channels, b + ".convs1" + i, channels, kb, c.dilations[d],
                             true);
                    t = snake(t, length, channels, b + ".acts2" + i);
                    t = conv(t, length, channels, b + ".convs2" + i, channels, kb, 1, true);
                    for (std::size_t e = 0; e < state.size(); ++e) {
                        state[e] += t[e];
                    }
                }
                for (std::size_t e = 0; e < sum.size(); ++e) {
                    sum[e] += state[e];
                }
            }
            for (std::size_t e = 0; e < sum.size(); ++e) {
                x[e] = sum[e] / static_cast<double>(c.block_kernels.size());
            }
        }
        x = snake(x, length, channels, key + ".act_post");
        x = conv(x, length, channels, key + ".conv_post", 2, 7, 1, false);
        if (c.clip_output) {
            for (double& value : x) {
                value = std::isfinite(value) ? std::clamp(value, -1.0, 1.0) : value;
            }
        }
        return x;
    }

    // `mel` is [T][mel bin][channel], as the audio decoder writes it.
    std::vector<double> vocode(const std::vector<double>& mel, std::int64_t frames) const {
        const std::int64_t bins = config.mel_bins;
        std::vector<double> base_in(static_cast<std::size_t>(frames * 2 * bins));
        for (std::int64_t t = 0; t < frames; ++t) {
            for (std::int64_t m = 0; m < bins; ++m) {
                for (std::int64_t c = 0; c < 2; ++c) {
                    base_in[static_cast<std::size_t>(t * 2 * bins + c * bins + m)] =
                        mel[static_cast<std::size_t>((t * bins + m) * 2 + c)];
                }
            }
        }
        std::int64_t length = frames;
        const std::vector<double> base = generator(config.base, "vocoder.vocoder", base_in, length);
        // The causal STFT of each channel, its magnitude, the mel projection and its log.
        const std::int64_t hop = config.hop, n_fft = config.n_fft, lead = n_fft - hop;
        const std::int64_t stft_bins = n_fft / 2 + 1;
        const std::int64_t stft_frames = length / hop;
        const std::vector<double>& basis = w.values("vocoder.mel_stft.stft_fn.forward_basis");
        const std::vector<double>& mel_basis = w.values("vocoder.mel_stft.mel_basis");
        std::vector<double> mel2(static_cast<std::size_t>(stft_frames * 2 * bins));
        std::vector<double> channels_first(static_cast<std::size_t>(2 * length));
        for (std::int64_t c = 0; c < 2; ++c) {
            for (std::int64_t s = 0; s < length; ++s) {
                channels_first[static_cast<std::size_t>(c * length + s)] =
                    base[static_cast<std::size_t>(s * 2 + c)];
            }
            for (std::int64_t f = 0; f < stft_frames; ++f) {
                std::vector<double> magnitude(static_cast<std::size_t>(stft_bins));
                for (std::int64_t b = 0; b < stft_bins; ++b) {
                    double re = 0.0, im = 0.0;
                    for (std::int64_t k = 0; k < n_fft; ++k) {
                        const std::int64_t s = f * hop - lead + k;
                        const double sample =
                            s < 0 ? 0.0 : base[static_cast<std::size_t>(s * 2 + c)];
                        re += sample * basis[static_cast<std::size_t>(b * n_fft + k)];
                        im += sample * basis[static_cast<std::size_t>((stft_bins + b) * n_fft + k)];
                    }
                    magnitude[static_cast<std::size_t>(b)] = std::sqrt(re * re + im * im);
                }
                for (std::int64_t m = 0; m < bins; ++m) {
                    double sum = 0.0;
                    for (std::int64_t b = 0; b < stft_bins; ++b) {
                        sum += mel_basis[static_cast<std::size_t>(m * stft_bins + b)] *
                               magnitude[static_cast<std::size_t>(b)];
                    }
                    mel2[static_cast<std::size_t>(f * 2 * bins + c * bins + m)] =
                        std::log(std::max(sum, 1e-5));
                }
            }
        }
        std::int64_t extension_length = stft_frames;
        const std::vector<double> residual =
            generator(config.extension, "vocoder.bwe_generator", mel2, extension_length);
        return test::finish_exact(channels_first, length, 2, ltx2::skip_resampler_taps(), residual,
                                  3 * length);
    }
};

using test::refused;

// Configuration and samples() are pure sizing APIs. Exercise their large-count refusals without
// constructing large weights, creating large signals, or asking vocode() to allocate anything.
void check_configuration_sizes() {
    const VocoderConfig config = small_config();
    KINOMTL_EXPECT(config.base.upsampling() == 4 && config.base.final_channels() == 4 &&
                       config.extension.upsampling() == 12 &&
                       config.extension.final_channels() == 2,
                   "the small vocoder's stage sizes changed");
    const VocoderConfig production = VocoderConfig::ltx();
    KINOMTL_EXPECT(production.base.upsampling() == 160 && production.base.final_channels() == 24 &&
                       production.extension.upsampling() == 240 &&
                       production.extension.final_channels() == 16,
                   "the production vocoder's stage sizes changed");
    VocoderGeneratorConfig invalid = config.base;
    for (const int rate : {0, -1}) {
        invalid.upsample_rates = {rate};
        KINOMTL_EXPECT(refused([&] { (void)invalid.upsampling(); }),
                       "a nonpositive upsample rate was accepted");
    }
    invalid.upsample_rates = {std::numeric_limits<int>::max(), 2};
    KINOMTL_EXPECT(refused([&] { (void)invalid.upsampling(); }),
                   "an upsampling factor outside its int result was accepted");
    invalid.upsample_rates = {std::numeric_limits<int>::max(), std::numeric_limits<int>::max(),
                              std::numeric_limits<int>::max()};
    KINOMTL_EXPECT(refused([&] { (void)invalid.upsampling(); }),
                   "an upsampling factor overflowing 64 bits was accepted");
    invalid = config.base;
    invalid.upsample_rates.assign(32, 2);
    KINOMTL_EXPECT(refused([&] { (void)invalid.final_channels(); }),
                   "more halving stages than channel bits were accepted");
    invalid.upsample_rates = {2};
    for (const int channels : {0, -1, 3}) {
        invalid.initial_channels = channels;
        KINOMTL_EXPECT(refused([&] { (void)invalid.final_channels(); }),
                       "a nonpositive or indivisible channel count was accepted");
    }
}

void check_sample_sizes(const Vocoder& vocoder) {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    constexpr auto last_frames = maximum / 12;
    KINOMTL_EXPECT(vocoder.samples(0) == 0 && vocoder.samples(1) == 12 &&
                       vocoder.samples(last_frames) == last_frames * 12,
                   "representable sample counts changed");
    for (const auto frames : {std::int64_t{-1}, last_frames + 1, maximum}) {
        KINOMTL_EXPECT(refused([&] { (void)vocoder.samples(frames); }),
                       "a negative or overflowing sample count was accepted");
    }
}

}  // namespace

int main() {
    return kinomtl::test::run("vocoder", [] {
        check_configuration_sizes();
        runtime::Gpu gpu;
        const test::TemporaryDirectory directory;
        const VocoderConfig config = small_config();
        const Weights weights = make_weights(config);
        const std::filesystem::path path = directory.path / "vocoder.safetensors";
        write_checkpoint(path, weights);
        const runtime::SafetensorsFile file(path);

        // 23 mel frames: 92 base samples (not a multiple of the activation's 64-row blocks), 23
        // STFT frames, 276 output samples.
        constexpr std::int64_t kFrames = 23;
        const std::int64_t columns = 2 * config.mel_bins;
        std::mt19937_64 generator(31);
        std::normal_distribution<float> normal(-2.0f, 1.5f);
        std::vector<double> mel(static_cast<std::size_t>(kFrames * columns));
        for (double& value : mel) {
            value = static_cast<double>(static_cast<_Float16>(normal(generator)));
        }
        const std::vector<double> exact = Exact{config, weights}.vocode(mel, kFrames);

        struct Case {
            const char* name;
            Vocoder::Precision precision;
            double rms_bound;  // of the waveform's RMS
        };
        // FP32 measures 1.6e-7 of the RMS here and FP16, which keeps signals and weights at 11
        // bits, 6e-4; a misplaced tap, stage or block is wrong by the waveform's size.
        const Case cases[] = {{"FP32", Vocoder::Precision::fp32(), 1e-5},
                              {"FP16", Vocoder::Precision::fp16(), 1e-2}};
        for (const Case& c : cases) {
            Vocoder vocoder(gpu, file, config, {c.precision});
            const std::uint64_t built = runtime::pipeline_builds();
            check_sample_sizes(vocoder);
            const std::int64_t samples = vocoder.samples(kFrames);
            KINOMTL_EXPECT(samples == 276,
                           std::string(c.name) + ": 23 frames do not make 276 samples");
            runtime::Buffer mel_buffer = gpu.new_buffer(
                runtime::Signal::bytes(DType::f16, kFrames, columns, vocoder.mel_guard()),
                runtime::Storage::shared, runtime::Residency::activations, "mel");
            std::ranges::fill(mel_buffer.bytes().write().first(mel_buffer.size()),
                              static_cast<std::byte>(0x7E));  // NaN guards: cleared
            const runtime::Signal signal =
                runtime::Signal::in(mel_buffer, DType::f16, kFrames, columns, vocoder.mel_guard());
            for (std::size_t i = 0; i < mel.size(); ++i) {
                signal.host.store<_Float16>(i, static_cast<_Float16>(mel[i]));
            }
            std::vector<float> runs[2];
            for (std::vector<float>& run : runs) {
                runtime::Buffer pcm = gpu.new_buffer(static_cast<std::size_t>(samples * 2) * 4,
                                                     runtime::Storage::shared,
                                                     runtime::Residency::activations, "pcm");
                vocoder.vocode(signal, runtime::view(pcm, DType::f32, {samples, 2}));
                const auto data = pcm.bytes().values<float>();
                run.assign(data.begin(), data.begin() + samples * 2);
            }
            KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                           std::string(c.name) + ": a vocode builds no pipeline, " +
                               std::to_string(runtime::pipeline_builds() - built) + " built");
            double squares = 0.0, ref_squares = 0.0, worst = 0.0, scale = 0.0;
            for (std::size_t i = 0; i < exact.size(); ++i) {
                const double d = runs[0][i] - exact[i];
                squares += d * d;
                ref_squares += exact[i] * exact[i];
                worst = std::max(worst, std::fabs(d));
                scale = std::max(scale, std::fabs(exact[i]));
            }
            const double rms = std::sqrt(squares / exact.size());
            const double ref_rms = std::sqrt(ref_squares / exact.size());
            std::print(
                "vocoder, {}: {:d} samples, rms error {:.3g} of rms {:.3g} ({:.3g}), max |error| "
                "{:.3g} of max |exact| {:.3g}\n",
                c.name, exact.size() / 2, rms, ref_rms, rms / ref_rms, worst, scale);
            KINOMTL_EXPECT(ref_rms > 0.01, std::string(c.name) + ": the waveform is near silent");
            KINOMTL_EXPECT(rms <= c.rms_bound * ref_rms,
                           std::string(c.name) + ": the waveform's RMS error is too large");
            KINOMTL_EXPECT(worst <= 16 * c.rms_bound * scale,
                           std::string(c.name) + ": the waveform's largest error is too large");
            KINOMTL_EXPECT(runs[0] == runs[1], std::string(c.name) + ": two vocodings differ");

            // An infinite mel value makes the waveform not finite, and the vocoder refuses it:
            // neither the base generator's clip nor the last one may hide it.
            signal.host.store<_Float16>(
                0, static_cast<_Float16>(std::numeric_limits<float>::infinity()));
            runtime::Buffer pcm =
                gpu.new_buffer(static_cast<std::size_t>(samples * 2) * 4, runtime::Storage::shared,
                               runtime::Residency::activations, "pcm");
            std::string message;
            try {
                vocoder.vocode(signal, runtime::view(pcm, DType::f32, {samples, 2}));
            } catch (const Error& error) {
                message = error.what();
            }
            KINOMTL_EXPECT(message.contains("LTX vocoder: the waveform is not finite at sample "),
                           std::string(c.name) + ": an infinite mel value is refused: " + message);
        }
    });
}
