// The vocoder kernel family's shared header: argument-table slots and parameter structs that
// vocoder.metal and its host code both use. Every field is a 4-byte scalar, so the layouts agree
// in MSL and C++.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace vocoder {

// The alias-free activation's geometry, which the snake kernel's indexing assumes: BigVGAN's 2x
// upsampler (12 taps, replicate padding of 5, a crop of 15 on each side), and its low-pass filter
// back down (12 taps at stride 2, replicate padding of 5 and 6). Then the rows one thread takes.
// Enumerators, because MSL keeps program-scope variables in the constant address space.
enum SnakeGeometry : unsigned int {
    kSnakeTaps = 12,
    kSnakeUpPad = 5,
    kSnakeUpCrop = 15,
    kSnakeDownPad = 5,
    kSnakeRun = 64,
};

// Slots of kinomtl_vocoder_snake_*.
enum SnakeSlot : unsigned int {
    kSnakeInput = 0,   // TI [L][C]
    kSnakeUp = 1,      // F32 [12]: the upsampler's taps, in the constant address space
    kSnakeDown = 2,    // F32 [12]: the low-pass filter's taps, likewise
    kSnakeAlpha = 3,   // F32 [C]: exp(alpha)
    kSnakeBeta = 4,    // F32 [C]: exp(beta) + 1e-9
    kSnakeOutput = 5,  // TO [L][C]
    kSnakeParams = 6,
};

struct SnakeParams {
    unsigned int channels;  // C, the rows' stride in and out
    unsigned int length;    // L
};

// Slots of kinomtl_vocoder_magnitude: |X| of a spectrum's complex bins.
enum MagnitudeSlot : unsigned int {
    kMagnitudeSpectrum = 0,  // F32 [rows][2 bins]: the real parts, then the imaginary parts
    kMagnitudeOutput = 1,    // F32 [rows][bins]
    kMagnitudeParams = 2,
};

struct MagnitudeParams {
    unsigned int rows;
    unsigned int bins;
};

// Slots of kinomtl_vocoder_deinterleave: interleaved channels into one row of samples each.
enum DeinterleaveSlot : unsigned int {
    kDeinterleaveInput = 0,   // F32 [L][channels]
    kDeinterleaveOutput = 1,  // F32: channel c's sample s at c * channel_stride + s
    kDeinterleaveParams = 2,
};

struct DeinterleaveParams {
    unsigned int length;
    unsigned int channels;
    unsigned int channel_stride;
};

// The bandwidth extension's skip resampler: a Hann-windowed sinc, ratio 3, rolloff 0.99, 43 taps,
// replicate padding of 7 and a crop of 42 before and 40 after.
enum SkipGeometry : unsigned int {
    kSkipRatio = 3,
    kSkipTaps = 43,
    kSkipPad = 7,
    kSkipCrop = 42,
};

// Slots of kinomtl_vocoder_finish_*: out = clamp(3x resample of the base + residual, -1, 1), or
// the sum itself where it is not finite.
enum FinishSlot : unsigned int {
    kFinishBase = 0,      // F32: channel c's base samples at c * base_stride, L of them
    kFinishFilter = 1,    // F32 [43]: the resampler's taps
    kFinishResidual = 2,  // TR [3 L][channels]: the bandwidth extension's output
    kFinishOutput = 3,    // F32 [samples][channels], interleaved
    kFinishParams = 4,
};

struct FinishParams {
    unsigned int base_length;  // L
    unsigned int base_stride;
    unsigned int channels;
    unsigned int samples;  // output samples, at most 3 L
};

}  // namespace vocoder
}  // namespace ltx2
}  // namespace kinomtl
