// Log-mel spectrograms of audio, in FP32 throughout: a band-limited resampler to the spectrogram's
// rate (a Hann-windowed sinc), the slaney mel scale's triangular filterbank, and one kernel that
// takes each frame through a reflect-padded periodic Hann window, a 1024-point FFT in place in
// threadgroup memory, the bins' magnitudes, the mel bands and their log.
//
// FP32, not FP16: the log keeps bands down to its floor of 1e-5, five orders of magnitude below a
// loud frame's peak bins, and FP16's rounding of the transform (about 5e-4 of the frame's scale)
// would bury them. Safe math throughout; sines and cosines of multiples of pi through sinpi and
// cospi, so that no argument is rounded before them. Extents are run-time parameters; every loop
// is bounded by a parameter the host checks or by the transform's fixed size.
#include <metal_stdlib>

#include "engine/kernels/spectrogram.h"

using namespace metal;
using namespace kinomtl::kernels::spectrogram;

// Thread n writes output frame n of every channel: the window's taps for its phase j, computed
// here from small integers so that their precision does not depend on n, applied to each channel.
// t comes from the exact integer k target - j source, rounded once by its scale: written as
// k / source - j / target, two quotients near 1 cancel to under 0.02 before the multiply by base
// (316.8 from 22.05 kHz), which rounds t by about 3e-5 and the output by 1e-5 of its scale.
[[kernel]] void resample_sinc_hann(const device float* input [[buffer(kResampleInput)]],
                                   device float* output [[buffer(kResampleOutput)]],
                                   constant ResampleParams& p [[buffer(kResampleParams)]],
                                   uint n [[thread_position_in_grid]]) {
    if (n >= p.out_frames) {
        return;
    }
    const uint q = n / p.target;
    const uint j = n - q * p.target;
    // The window's first tap lies at or above center - half_span; one more on each side covers
    // the rounding of both.
    const float center = float(j) * p.step;
    const int first = int(floor(center - p.half_span)) - 1;
    const int origin = int(q * p.source);
    const uint channels = min(p.channels, uint(kMaxChannels));
    float sums[kMaxChannels] = {0.0f, 0.0f};
    for (uint i = 0u; i < p.taps; ++i) {
        const int k = first + int(i);
        const float t = float(k * int(p.target) - int(j * p.source)) * p.t_scale;
        const int frame = origin + k;
        if (fabs(t) > p.width || frame < 0 || frame >= int(p.frames)) {
            continue;
        }
        const float window = cospi(t / (2.0f * p.width));
        const float sinc = t == 0.0f ? 1.0f : sinpi(t) / (M_PI_F * t);
        const float tap = sinc * (window * window) * p.gain;
        for (uint c = 0u; c < channels; ++c) {
            sums[c] = fma(tap, input[uint(frame) * p.channels + c], sums[c]);
        }
    }
    for (uint c = 0u; c < channels; ++c) {
        output[n * p.channels + c] = sums[c];
    }
}

// The frequency of mel point i on the slaney scale: 200 / 3 Hz per mel up to 15 mels (1 kHz),
// then a factor of 6.4 every 27 mels.
inline float mel_point_hz(uint i, constant MelScaleParams& s) {
    const float mel = s.mel_min + (s.mel_max - s.mel_min) * float(i) / float(s.mels + 1u);
    return mel < 15.0f ? mel * (200.0f / 3.0f) : 1000.0f * exp(log(6.4f) / 27.0f * (mel - 15.0f));
}

// Thread (f, m) writes band m's weight of bin f (MelScaleParams).
[[kernel]] void mel_filterbank_slaney(device float* filterbank [[buffer(kFilterbankOutput)]],
                                      constant MelScaleParams& s [[buffer(kFilterbankParams)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    const uint f = gid.x;
    const uint m = gid.y;
    if (f >= s.bins || m >= s.mels) {
        return;
    }
    const float low = mel_point_hz(m, s);
    const float middle = mel_point_hz(m + 1u, s);
    const float high = mel_point_hz(m + 2u, s);
    const float hz = float(f) * s.bin_hz;
    const float rising = (hz - low) / (middle - low);
    const float falling = (high - hz) / (high - middle);
    filterbank[m * s.bins + f] = max(0.0f, min(rising, falling)) * (2.0f / (high - low));
}

// Position n's five base-4 digits reversed: where an in-place decimation-in-time transform takes
// input sample n.
inline uint reversed_digits(uint n) {
    return ((n & 3u) << 8) | ((n & 12u) << 4) | (n & 48u) | ((n & 192u) >> 4) | ((n & 768u) >> 8);
}

// One threadgroup per (mel frame, input channel), kFftThreads threads. The frame's samples are
// windowed into threadgroup memory in digit-reversed order and transformed in place by five
// radix-4 decimation-in-time passes, each thread one butterfly per pass over four places no other
// thread touches in that pass. One 8 KiB buffer, so that the kernel's threadgroup memory stays
// within half of the 32 KiB limit, which Metal's shader validation needs to instrument it. Then
// the bins' magnitudes, and each band summed by four lanes over the bins of its triangle (with one
// bin to spare on each side, where its weights are zero).
template <typename T>
[[kernel]] void log_mel(const device float* input [[buffer(kLogMelInput)]],
                        const device float* filterbank [[buffer(kLogMelFilterbank)]],
                        device T* output [[buffer(kLogMelOutput)]],
                        constant LogMelParams& p [[buffer(kLogMelParams)]],
                        uint local [[thread_index_in_threadgroup]],
                        uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float2 spectrum[kFftSize];
    threadgroup float magnitude[kFftSize / 2u + 1u];
    // Uniform over the threadgroup, before any barrier.
    if (group.x >= p.mel_frames || group.y >= p.in_channels) {
        return;
    }
    const uint channel = group.y;
    const int start = int(group.x * p.hop) - int(kFftSize / 2u);
    const int last = int(p.frames) - 1;
    for (uint r = 0u; r < 4u; ++r) {
        const uint n = local + r * kFftThreads;
        int s = start + int(n);
        s = s < 0 ? -s : s;
        s = s > last ? 2 * last - s : s;
        const float window = sinpi(float(n) / float(kFftSize));
        spectrum[reversed_digits(n)] =
            float2(input[uint(s) * p.in_channels + channel] * (window * window), 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint quarter = 1u; quarter < kFftSize; quarter *= 4u) {
        // Butterfly `local` of this pass joins four transforms of `quarter` points into one of
        // 4 quarter: element k of each, quarter apart, twiddled by exp(-2 pi i r k / (4 quarter)),
        // and its four outputs written back where its inputs were.
        const uint k = local & (quarter - 1u);
        const uint first = (local - k) * 4u + k;
        float2 v[4];
        for (uint r = 0u; r < 4u; ++r) {
            const float2 x = spectrum[first + r * quarter];
            const float turn = -float(r * k) / float(2u * quarter);
            const float c = cospi(turn);
            const float s = sinpi(turn);
            v[r] = float2(x.x * c - x.y * s, x.x * s + x.y * c);
        }
        const float2 even_sum = v[0] + v[2];
        const float2 even_difference = v[0] - v[2];
        const float2 odd_sum = v[1] + v[3];
        // -i (v1 - v3)
        const float2 odd_turned = float2(v[1].y - v[3].y, v[3].x - v[1].x);
        spectrum[first] = even_sum + odd_sum;
        spectrum[first + quarter] = even_difference + odd_turned;
        spectrum[first + 2u * quarter] = even_sum - odd_sum;
        spectrum[first + 3u * quarter] = even_difference - odd_turned;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint bins = min(p.scale.bins, kFftSize / 2u + 1u);
    for (uint k = local; k < bins; k += kFftThreads) {
        const float2 x = spectrum[k];
        magnitude[k] = sqrt(x.x * x.x + x.y * x.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint band = local / 4u;
    const uint lane = local % 4u;
    float sum = 0.0f;
    if (band < p.scale.mels) {
        const int low = int(floor(mel_point_hz(band, p.scale) / p.scale.bin_hz)) - 1;
        const int high = int(ceil(mel_point_hz(band + 2u, p.scale) / p.scale.bin_hz)) + 1;
        const device float* weights = filterbank + band * p.scale.bins;
        for (int f = max(low, 0) + int(lane); f <= min(high, int(bins) - 1); f += 4) {
            sum = fma(weights[f], magnitude[f], sum);
        }
    }
    // The band's four lanes are neighbors in one simdgroup.
    sum += simd_shuffle_xor(sum, 1u);
    sum += simd_shuffle_xor(sum, 2u);
    if (band < p.scale.mels && lane == 0u) {
        const T value = T(log(max(sum, p.floor)));
        const uint row = (group.x * p.scale.mels + band) * p.out_channels;
        // Mono input feeds every output channel; otherwise each channel its own.
        const uint end = p.in_channels == 1u ? p.out_channels : channel + 1u;
        for (uint o = channel; o < end; ++o) {
            output[row + o] = value;
        }
    }
}

// FP16, as a convolution reads its input, or FP32 for measurements.
template [[host_name("log_mel_f16")]] [[kernel]] decltype(log_mel<half>) log_mel<half>;
template [[host_name("log_mel_f32")]] [[kernel]] decltype(log_mel<float>) log_mel<float>;
