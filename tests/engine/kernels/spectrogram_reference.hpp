// CPU references in double for the spectrogram family's tests and the audio encoder's: the
// Hann-windowed sinc resampler built as a full kernel per output phase, padded and strided over
// its input, every tap clamped to the window's reach; the slaney mel filterbank; and the log-mel
// spectrogram of reflect-padded, Hann-windowed frames through a direct DFT. Audio is
// [frames][channels], interleaved.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "tests/support/parallel.hpp"

namespace kinomtl::test {

// Resamples `x`, `frames` x `channels` at rate `from`, to rate `to`: with the rates divided by
// their greatest common divisor, source and target, and base = min(source, target) rolloff, the
// kernel of phase j holds, for i below 2 reach + source, reach = ceil(width source / base), the
// tap at t = ((i - reach) / source - j / target) base clamped to [-width, width]:
// sinc(t) cos(pi t / (2 width))^2 base / source. The input is padded with reach zeros before and
// reach + source after, and output frame q target + j sums kernel j against the padded frames
// from q source on; ceil(target frames / source) frames are kept.
inline std::vector<double> resample_exact(const std::vector<double>& x, std::int64_t frames,
                                          int channels, int from, int to, int width = 6,
                                          double rolloff = 0.99) {
    const int divisor = std::gcd(from, to);
    const std::int64_t source = from / divisor;
    const std::int64_t target = to / divisor;
    const double base = static_cast<double>(std::min(source, target)) * rolloff;
    const auto reach =
        static_cast<std::int64_t>(std::ceil(width * static_cast<double>(source) / base));
    const std::int64_t length = 2 * reach + source;
    std::vector<double> kernel(static_cast<std::size_t>(target * length));
    for (std::int64_t j = 0; j < target; ++j) {
        for (std::int64_t i = 0; i < length; ++i) {
            double t = (static_cast<double>(i - reach) / static_cast<double>(source) -
                        static_cast<double>(j) / static_cast<double>(target)) *
                       base;
            t = std::clamp(t, -static_cast<double>(width), static_cast<double>(width));
            const double window = std::cos(t * M_PI / width / 2.0);
            const double sinc = t == 0.0 ? 1.0 : std::sin(M_PI * t) / (M_PI * t);
            kernel[static_cast<std::size_t>(j * length + i)] =
                sinc * window * window * base / static_cast<double>(source);
        }
    }
    const std::int64_t out_frames = (target * frames + source - 1) / source;
    std::vector<double> y(static_cast<std::size_t>(out_frames * channels));
    for (std::int64_t n = 0; n < out_frames; ++n) {
        const std::int64_t q = n / target;
        const std::int64_t j = n % target;
        for (int c = 0; c < channels; ++c) {
            double sum = 0.0;
            for (std::int64_t i = 0; i < length; ++i) {
                const std::int64_t frame = q * source + i - reach;
                if (frame >= 0 && frame < frames) {
                    sum += kernel[static_cast<std::size_t>(j * length + i)] *
                           x[static_cast<std::size_t>(frame * channels + c)];
                }
            }
            y[static_cast<std::size_t>(n * channels + c)] = sum;
        }
    }
    return y;
}

// A frequency on the slaney mel scale, and back: linear at 200 / 3 Hz per mel below 1 kHz
// (15 mels), a factor of 6.4 every 27 mels above.
inline double slaney_hz_to_mel(double hz) {
    return hz < 1000.0 ? hz * 3.0 / 200.0 : 15.0 + std::log(hz / 1000.0) * 27.0 / std::log(6.4);
}
inline double slaney_mel_to_hz(double mel) {
    return mel < 15.0 ? mel * 200.0 / 3.0 : 1000.0 * std::exp((mel - 15.0) * std::log(6.4) / 27.0);
}

// The slaney filterbank [mels][n_fft / 2 + 1]: bin f at f (rate / 2) / (n_fft / 2) Hz; mel points
// equally spaced in mels from f_min to f_max; band m the triangle from point m up to m + 1 and
// down to m + 2, times 2 / (hz(m + 2) - hz(m)).
inline std::vector<double> mel_filterbank_exact(int rate, int n_fft, int mels, double f_min,
                                                double f_max) {
    const int bins = n_fft / 2 + 1;
    const double low = slaney_hz_to_mel(f_min);
    const double high = slaney_hz_to_mel(f_max);
    std::vector<double> points(static_cast<std::size_t>(mels + 2));
    for (int i = 0; i < mels + 2; ++i) {
        points[static_cast<std::size_t>(i)] = slaney_mel_to_hz(low + (high - low) * i / (mels + 1));
    }
    std::vector<double> bank(static_cast<std::size_t>(mels * bins));
    for (int m = 0; m < mels; ++m) {
        const double f0 = points[static_cast<std::size_t>(m)];
        const double f1 = points[static_cast<std::size_t>(m + 1)];
        const double f2 = points[static_cast<std::size_t>(m + 2)];
        for (int f = 0; f < bins; ++f) {
            const double hz = f * static_cast<double>(rate / 2) / (n_fft / 2);
            const double weight =
                std::max(0.0, std::min((hz - f0) / (f1 - f0), (f2 - hz) / (f2 - f1)));
            bank[static_cast<std::size_t>(m * bins + f)] = weight * 2.0 / (f2 - f0);
        }
    }
    return bank;
}

// The log-mel spectrogram [1 + frames / hop][mels][out_channels] of `x`, `frames` x `channels`:
// frame t is x's frames t hop - n_fft / 2 to t hop + n_fft / 2 - 1, each index reflected at the
// ends (-i reads i, frames - 1 + i reads frames - 1 - i), times the periodic Hann window
// sin(pi n / n_fft)^2; a direct DFT's magnitudes for bins 0 to n_fft / 2; through `bank`; and
// log(max(mel, floor)). Output channel o reads channel o, or channel 0 of mono input.
inline std::vector<double> log_mel_exact(const std::vector<double>& x, std::int64_t frames,
                                         int channels, int out_channels, int n_fft, int hop,
                                         const std::vector<double>& bank, int mels, double floor) {
    const int bins = n_fft / 2 + 1;
    const std::int64_t mel_frames = 1 + frames / hop;
    std::vector<double> cosines(static_cast<std::size_t>(n_fft));
    std::vector<double> sines(static_cast<std::size_t>(n_fft));
    for (int n = 0; n < n_fft; ++n) {
        cosines[static_cast<std::size_t>(n)] = std::cos(2.0 * M_PI * n / n_fft);
        sines[static_cast<std::size_t>(n)] = std::sin(2.0 * M_PI * n / n_fft);
    }
    std::vector<double> out(static_cast<std::size_t>(mel_frames * mels * out_channels));
    parallel_for(static_cast<std::size_t>(mel_frames * channels), [&](std::size_t index) {
        const auto t = static_cast<std::int64_t>(index) / channels;
        const auto c = static_cast<int>(static_cast<std::int64_t>(index) % channels);
        std::vector<double> frame(static_cast<std::size_t>(n_fft));
        for (int n = 0; n < n_fft; ++n) {
            std::int64_t s = t * hop + n - n_fft / 2;
            s = s < 0 ? -s : s;
            s = s > frames - 1 ? 2 * (frames - 1) - s : s;
            const double window = std::sin(M_PI * n / n_fft);
            frame[static_cast<std::size_t>(n)] =
                x[static_cast<std::size_t>(s * channels + c)] * window * window;
        }
        std::vector<double> magnitude(static_cast<std::size_t>(bins));
        for (int k = 0; k < bins; ++k) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < n_fft; ++n) {
                const auto phase =
                    static_cast<std::size_t>((static_cast<std::int64_t>(k) * n) % n_fft);
                re += frame[static_cast<std::size_t>(n)] * cosines[phase];
                im -= frame[static_cast<std::size_t>(n)] * sines[phase];
            }
            magnitude[static_cast<std::size_t>(k)] = std::hypot(re, im);
        }
        for (int m = 0; m < mels; ++m) {
            double mel = 0.0;
            for (int k = 0; k < bins; ++k) {
                mel += bank[static_cast<std::size_t>(m * bins + k)] *
                       magnitude[static_cast<std::size_t>(k)];
            }
            const double value = std::log(std::max(mel, floor));
            for (int o = channels == 1 ? 0 : c; o < (channels == 1 ? out_channels : c + 1); ++o) {
                out[static_cast<std::size_t>((t * mels + m) * out_channels + o)] = value;
            }
        }
    });
    return out;
}

}  // namespace kinomtl::test
