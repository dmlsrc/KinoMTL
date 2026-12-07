// The vocoder kernels (vocoder.metal) on the host: the alias-free SnakeBeta activation, the
// magnitude of a spectrum, the base waveform split into rows of one channel, and the final mix of
// the 3x skip resampler with the bandwidth extension. Signals are the runtime's
// (runtime/tensor.hpp).
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <array>
#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class VocoderKernels {
   public:
    explicit VocoderKernels(runtime::Gpu& gpu);

    // The activation from a signal of type `in` to one of type `out`, F32 or F16 each.
    const runtime::Pipeline& snake(runtime::DType in, runtime::DType out) const;

    runtime::Pipeline snake_f32_f32;
    runtime::Pipeline snake_f32_f16;
    runtime::Pipeline snake_f16_f16;
    runtime::Pipeline snake_f16_f32;
    runtime::Pipeline magnitude;
    runtime::Pipeline deinterleave;
    runtime::Pipeline finish_f32;
    runtime::Pipeline finish_f16;
};

// One activation's parameters, as GPU addresses of F32 arrays: the upsampler's and the low-pass
// filter's 12 taps, and per channel exp(alpha) and exp(beta) + 1e-9.
struct SnakeParameters {
    std::uint64_t up = 0;
    std::uint64_t down = 0;
    std::uint64_t alpha = 0;
    std::uint64_t beta = 0;
};

// The 3x skip resampler's 43 taps for a Hann window: tap i at position (i / 3 - 7) * 0.99, sinc
// times cos^2 of the clamped position, times 0.33.
std::array<float, 43> skip_resampler_taps();

// The activation of `input` into `output`, both [L, C] F32 or F16 with the same extents. The
// output cannot be the input.
void encode_snake(const VocoderKernels& kernels, runtime::CommandBuffer& commands,
                  const runtime::Signal& input, const runtime::Signal& output,
                  const SnakeParameters& parameters);

// The magnitude of each complex bin: `spectrum` F32 [rows, 2 bins] (each row's real parts, then
// its imaginary parts) into `output` F32 [rows, bins].
void encode_magnitude(const VocoderKernels& kernels, runtime::CommandBuffer& commands,
                      const runtime::TensorView& spectrum, const runtime::TensorView& output);

// The rows of an interleaved F32 [L, C] signal into channel c's samples at
// `output + c * channel_stride` (elements), each a row of L.
void encode_deinterleave(const VocoderKernels& kernels, runtime::CommandBuffer& commands,
                         const runtime::Signal& input, std::uint64_t output,
                         std::int64_t channel_stride);

// The final waveform: out[s, c] = clamp(3x resample of channel c's base samples + residual[s, c],
// -1, 1) for s < samples, or the sum itself where it is not finite. The base's channel c holds
// `base_length` F32 samples at `base + c * base_stride` (elements); `filter` is
// skip_resampler_taps() on the GPU; the residual is [3 base_length, C] F32 or F16; `output` is
// dense F32 [samples, C].
void encode_finish(const VocoderKernels& kernels, runtime::CommandBuffer& commands,
                   std::uint64_t base, std::int64_t base_length, std::int64_t base_stride,
                   std::uint64_t filter, const runtime::Signal& residual,
                   const runtime::TensorView& output);

}  // namespace kinomtl::ltx2
