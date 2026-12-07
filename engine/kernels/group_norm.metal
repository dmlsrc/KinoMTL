// GroupNorm over channels-last FP16 activations, with FP32 statistics and affine, an optional
// residual, and an optional SiLU, rounded once, after both GroupNorm and SiLU. The statistics are
// two passes over the activation, the variance from each value's distance to the group's mean, each
// pass summing chunks of pixels into partial sums and then the partials per group in chunk order,
// so a run's sums are the same every time. Safe math: SiLU's exponential is precise.
#include <metal_stdlib>

#include "engine/kernels/epilogue.h"
#include "engine/kernels/group_norm.h"

using namespace metal;
using namespace kinomtl::kernels::group_norm;
using kinomtl::kernels::precise_silu;

// A threadgroup of channels / 4 threads sums its chunk of pixels: thread t holds channels 4t to
// 4t + 3, all in one group, and a group's threads are consecutive lanes of one simdgroup.
[[kernel]] void group_norm_partials(const device half* input [[buffer(kPartialsInput)]],
                                    const device float* statistics [[buffer(kPartialsStatistics)]],
                                    device float* partials [[buffer(kPartialsOutput)]],
                                    constant PartialsParams& p [[buffer(kPartialsParams)]],
                                    uint thread_index [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint chunk [[threadgroup_position_in_grid]]) {
    const uint group_threads = p.channels / p.groups / 4u;
    const uint group = thread_index / group_threads;
    const uint first = chunk * p.chunk_pixels;
    const uint last = min(first + p.chunk_pixels, p.pixels);
    const float mean = p.pass == 0u ? 0.0f : statistics[group];
    // One 64-bit base for the chunk, 32-bit offsets within it.
    const device half4* rows =
        reinterpret_cast<const device half4*>(input + (ulong)first * p.channels) + thread_index;
    const uint row_vectors = p.channels / 4u;
    float4 sum = float4(0.0f);
    for (uint pixel = 0u; pixel < last - first; ++pixel) {
        const float4 value = float4(rows[pixel * row_vectors]);
        if (p.pass == 0u) {
            sum += value;
        } else {
            const float4 centered = value - mean;
            sum += centered * centered;
        }
    }
    float total = (sum.x + sum.y) + (sum.z + sum.w);
    // The group's lanes are aligned to their count, a power of two, within the simdgroup.
    for (uint offset = group_threads / 2u; offset > 0u; offset /= 2u) {
        total += simd_shuffle_xor(total, (ushort)offset);
    }
    if (lane % group_threads == 0u) {
        partials[chunk * p.groups + group] = total;
    }
}

[[kernel]] void group_norm_finalize(const device float* partials [[buffer(kFinalizePartials)]],
                                    device float* statistics [[buffer(kFinalizeStatistics)]],
                                    constant FinalizeParams& p [[buffer(kFinalizeParams)]],
                                    uint group [[thread_position_in_grid]]) {
    if (group >= p.groups) {
        return;
    }
    float total = 0.0f;
    for (uint chunk = 0u; chunk < p.chunks; ++chunk) {
        total += partials[chunk * p.groups + group];
    }
    if (p.pass == 0u) {
        statistics[group] = total / p.count;
    } else {
        statistics[p.groups + group] = metal::precise::rsqrt(total / p.count + p.eps);
    }
}

// y = (x - mean) rstd gamma + beta, plus the residual, then SiLU, each optional after the affine;
// FP32 and one rounding. One thread per four channels of a pixel: the grid's x axis runs over a
// pixel's channel vectors, its y axis over the pixels.
[[kernel]] void group_norm_apply(const device half* input [[buffer(kApplyInput)]],
                                 const device float* statistics [[buffer(kApplyStatistics)]],
                                 const device float* gamma [[buffer(kApplyGamma)]],
                                 const device float* beta [[buffer(kApplyBeta)]],
                                 const device half* residual [[buffer(kApplyResidual)]],
                                 device half* output [[buffer(kApplyOutput)]],
                                 constant ApplyParams& p [[buffer(kApplyParams)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    const uint channel = gid.x * 4u;
    if (channel >= p.channels || gid.y >= p.pixels) {
        return;
    }
    const uint group = channel / p.group_channels;
    const float mean = statistics[group];
    const float rstd = statistics[p.channels / p.group_channels + group];
    // The host keeps pixels times channels below 2^31.
    const uint first = gid.y * p.channels + channel;
    const float4 x = float4(*reinterpret_cast<const device half4*>(input + first));
    const float4 normalized = (x - mean) * rstd;
    const float4 scaled = normalized * *reinterpret_cast<const device float4*>(gamma + channel);
    float4 y = scaled + *reinterpret_cast<const device float4*>(beta + channel);
    if (p.residual != 0u) {
        y += float4(*reinterpret_cast<const device half4*>(residual + first));
    }
    if (p.silu != 0u) {
        y = precise_silu(y);
    }
    *reinterpret_cast<device half4*>(output + first) = half4(y);
}
