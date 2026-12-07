// The LTX vocoder's kernels besides its products: the alias-free SnakeBeta activation, the
// magnitude of the bandwidth extension's spectrum, the base waveform split into one row per
// channel, and the final mix of the 3x skip resampler with the bandwidth extension's residual.
//
// The activation: SnakeBeta at each upsampled position from the six upsampler taps of its parity,
// then the 12-tap low-pass; replicate padding is index clamping. Each thread walks a run of one
// channel's rows, sliding its inputs and SnakeBeta values through registers (below). SnakeBeta
// squares the sine by multiplication.
//
// Safe math. Extents are run-time parameters; signals index in 32 bits, as the host checks.
#include <metal_stdlib>

#include "engine/kernels/epilogue.h"
#include "engine/models/ltx2/kernels/vocoder.h"

using namespace metal;
using namespace kinomtl::ltx2::vocoder;
using kinomtl::kernels::clip_finite;

// SnakeBeta from the upsampler's sum `acc` at one position: u = 2 acc, then u + sin(a u)^2 / d.
inline float snake_beta(float acc, float a, float d) {
    const float u = 2.0f * acc;
    const float sine = metal::precise::sin(a * u);
    return u + (sine * sine) / d;
}

// SnakeBeta of the upsampled signal at position p in [0, 2L): twice the transposed convolution's
// output at p + crop, the taps of its parity, each reading the replicate-padded input.
template <typename TI>
inline float snake_at(const device TI* column, uint stride, int length, int position,
                      constant float* up, float a, float d) {
    const int m = position + (int)kSnakeUpCrop;
    float acc = 0.0f;
    for (int k = m & 1; k < (int)kSnakeTaps; k += 2) {
        const int source = clamp((int)((uint)(m - k) >> 1u) - (int)kSnakeUpPad, 0, length - 1);
        acc = fma(float(column[(uint)source * stride]), up[k], acc);
    }
    return snake_beta(acc, a, d);
}

// The same from six input rows held in registers: rows r - 5 .. r of x, for the odd position whose
// parity takes the even taps (k = 2t reads row r - t) or the even one that takes the odd taps.
inline float snake_from(const thread float* rows, constant float* up, int parity, float a,
                        float d) {
    float acc = 0.0f;
    for (int t = 0; t < 6; ++t) {
        acc = fma(rows[5 - t], up[2 * t + parity], acc);
    }
    return snake_beta(acc, a, d);
}

// Output n of the activation computed afresh: the low-pass over SnakeBeta at upsampled positions
// 2n - 5 .. 2n + 6, each clamped to [0, 2L), as the outputs at either end need.
template <typename TI>
inline float snake_clamped(const device TI* column, uint stride, int length, int n,
                           constant float* up, constant float* down, float a, float d) {
    float acc = 0.0f;
    for (int j = 0; j < (int)kSnakeTaps; ++j) {
        const int position = clamp(2 * n - (int)kSnakeDownPad + j, 0, 2 * length - 1);
        acc = fma(snake_at(column, stride, length, position, up, a, d), down[j], acc);
    }
    return acc;
}

// Upsample by two, SnakeBeta x + sin(a x)^2 / b per channel, and low-pass back down, over a [L][C]
// signal. One thread per channel and run of kSnakeRun rows, so each lane of a simdgroup reads and
// writes the next channel of the same row. Output n low-passes SnakeBeta at upsampled positions
// 2n - 5 .. 2n + 6, clamped to [0, 2L) (the low-pass's replicate pad); position 2q + 1 reads input
// rows q - 2 .. q + 3 and position 2q rows q - 3 .. q + 2, clamped to [0, L) (the upsampler's).
// So between outputs 3 and L - 4, where no position is clamped, a thread slides the 11 rows
// n - 5 .. n + 5 and the 12 SnakeBeta values through registers: one row read and two SnakeBetas
// per output. The few outputs at either end compute each value afresh, clamped.
template <typename TI, typename TO>
[[kernel]] void kinomtl_vocoder_snake(
    const device TI* x [[buffer(kSnakeInput)]], constant float* up [[buffer(kSnakeUp)]],
    constant float* down [[buffer(kSnakeDown)]], const device float* alpha [[buffer(kSnakeAlpha)]],
    const device float* beta [[buffer(kSnakeBeta)]], device TO* out [[buffer(kSnakeOutput)]],
    constant SnakeParams& p [[buffer(kSnakeParams)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const int length = (int)p.length;
    const int n0 = (int)(gid.y * kSnakeRun);
    if (c >= p.channels || n0 >= length) {
        return;
    }
    const int n1 = min(n0 + (int)kSnakeRun, length);
    const uint stride = p.channels;
    const float a = alpha[c];
    const float d = beta[c];
    const device TI* column = x + c;
    device TO* target = out + c;
    // [first, last): outputs whose positions need no clamp.
    const int first = clamp(3, n0, n1);
    const int last = clamp(length - 3, first, n1);
    for (int n = n0; n < first; ++n) {
        target[(uint)n * stride] = TO(snake_clamped(column, stride, length, n, up, down, a, d));
    }
    if (first < last) {
        // rows[i] is input row n - 5 + i, clamped; values[j] SnakeBeta at position 2n - 5 + j.
        float rows[11];
        for (int i = 0; i < 11; ++i) {
            rows[i] = float(column[(uint)clamp(first - 5 + i, 0, length - 1) * stride]);
        }
        float values[12];
        for (int i = 0; i < 6; ++i) {
            values[2 * i] = snake_from(rows + i, up, 0, a, d);
            values[2 * i + 1] = snake_from(rows + i, up, 1, a, d);
        }
        for (int n = first; n < last; ++n) {
            float acc = 0.0f;
            for (int j = 0; j < (int)kSnakeTaps; ++j) {
                acc = fma(values[j], down[j], acc);
            }
            target[(uint)n * stride] = TO(acc);
            if (n + 1 < last) {
                for (int i = 0; i < 10; ++i) {
                    rows[i] = rows[i + 1];
                }
                rows[10] = float(column[(uint)min(n + 6, length - 1) * stride]);
                for (int j = 0; j < 10; ++j) {
                    values[j] = values[j + 2];
                }
                values[10] = snake_from(rows + 5, up, 0, a, d);
                values[11] = snake_from(rows + 5, up, 1, a, d);
            }
        }
    }
    for (int n = last; n < n1; ++n) {
        target[(uint)n * stride] = TO(snake_clamped(column, stride, length, n, up, down, a, d));
    }
}

template [[host_name("kinomtl_vocoder_snake_f32_f32")]] [[kernel]]
decltype(kinomtl_vocoder_snake<float, float>) kinomtl_vocoder_snake<float, float>;
template [[host_name("kinomtl_vocoder_snake_f32_f16")]] [[kernel]]
decltype(kinomtl_vocoder_snake<float, half>) kinomtl_vocoder_snake<float, half>;
template [[host_name("kinomtl_vocoder_snake_f16_f16")]] [[kernel]]
decltype(kinomtl_vocoder_snake<half, half>) kinomtl_vocoder_snake<half, half>;
template [[host_name("kinomtl_vocoder_snake_f16_f32")]] [[kernel]]
decltype(kinomtl_vocoder_snake<half, float>) kinomtl_vocoder_snake<half, float>;

// |X| = sqrt(re^2 + im^2) for each bin of each row. One thread per (bin, row).
[[kernel]] void kinomtl_vocoder_magnitude(const device float* spectrum
                                          [[buffer(kMagnitudeSpectrum)]],
                                          device float* out [[buffer(kMagnitudeOutput)]],
                                          constant MagnitudeParams& p [[buffer(kMagnitudeParams)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    const uint bin = gid.x;
    const uint row = gid.y;
    if (bin >= p.bins || row >= p.rows) {
        return;
    }
    const uint base = row * 2u * p.bins;
    const float re = spectrum[base + bin];
    const float im = spectrum[base + p.bins + bin];
    out[row * p.bins + bin] = metal::precise::sqrt(re * re + im * im);
}

// Channel c's sample s to c * channel_stride + s. One thread per (sample, channel).
[[kernel]] void kinomtl_vocoder_deinterleave(const device float* in [[buffer(kDeinterleaveInput)]],
                                             device float* out [[buffer(kDeinterleaveOutput)]],
                                             constant DeinterleaveParams& p
                                             [[buffer(kDeinterleaveParams)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    const uint s = gid.x;
    const uint c = gid.y;
    if (s >= p.length || c >= p.channels) {
        return;
    }
    out[c * p.channel_stride + s] = in[s * p.channels + c];
}

// out[s][c] = clamp(3 sum_k base_c[clamp((s + 42 - k) / 3 - 7, 0, L - 1)] f[k] + residual[s][c],
// -1, 1) over the taps k = s + 42 mod 3, s + 42 mod 3 + 3, ...: the 3x transposed convolution of
// the replicate-padded base, cropped, plus the bandwidth extension. A sum that is not finite is
// written unchanged, for the vocoder's finite check: clamp would make an infinity a bound and a
// NaN -1. One thread per (sample, channel), samples fastest.
template <typename TR>
[[kernel]] void kinomtl_vocoder_finish(const device float* base [[buffer(kFinishBase)]],
                                       const device float* filter [[buffer(kFinishFilter)]],
                                       const device TR* residual [[buffer(kFinishResidual)]],
                                       device float* out [[buffer(kFinishOutput)]],
                                       constant FinishParams& p [[buffer(kFinishParams)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    const uint s = gid.x;
    const uint c = gid.y;
    if (s >= p.samples || c >= p.channels) {
        return;
    }
    const device float* row = base + c * p.base_stride;
    const int last = (int)p.base_length - 1;
    const uint m = s + kSkipCrop;
    const uint k0 = m % kSkipRatio;
    // Input row (m - k) / 3 of the padded base for tap k, one lower for each tap after.
    int t = (int)((m - k0) / kSkipRatio) - (int)kSkipPad;
    float acc = 0.0f;
    for (uint k = k0; k < kSkipTaps; k += kSkipRatio, --t) {
        acc = fma(row[clamp(t, 0, last)], filter[k], acc);
    }
    const float skip = float(kSkipRatio) * acc;
    const uint index = s * p.channels + c;
    const float sum = skip + float(residual[index]);
    out[index] = clip_finite(sum);
}

template [[host_name("kinomtl_vocoder_finish_f32")]] [[kernel]]
decltype(kinomtl_vocoder_finish<float>) kinomtl_vocoder_finish<float>;
template [[host_name("kinomtl_vocoder_finish_f16")]] [[kernel]]
decltype(kinomtl_vocoder_finish<half>) kinomtl_vocoder_finish<half>;
