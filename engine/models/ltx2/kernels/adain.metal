// Adaptive instance normalization of a token-major latent (adain.hpp): each channel's mean and
// unbiased standard deviation over every token, and the restyle of each value from two latents'
// statistics, its level and its spread each by a factor of its own, with the region levels added.
// The statistics are two passes, the variance from each value's distance to the channel's mean.
// Each pass sums a fixed run of tokens per thread in order, pairs the threads' sums of a chunk in a
// tree, then per channel sums a few chunks per thread in order and pairs those sums in a tree: the
// rounding error grows with the few sums in order and the logarithm of the rest, and a run's sums
// are the same every time. The region levels are window means within each frame. FP32
// throughout, safe math.
#include <metal_stdlib>

#include "engine/models/ltx2/kernels/adain.h"

using namespace metal;
using namespace kinomtl::ltx2::adain;

// Threadgroup `chunk` sums its lanes x kTokensPerThread tokens of every channel into row `chunk`
// of `partials`, from F16 or F32 values (T4, half4 or float4).
template <typename T4>
void channel_partials(const device T4* input, const device float* statistics,
                      device float* partials, constant PartialsParams& p, threadgroup float4* sums,
                      uint thread_index, uint chunk) {
    const uint vector = thread_index & (p.vectors - 1u);
    const uint lane = thread_index / p.vectors;
    const uint chunk_tokens = p.lanes * kTokensPerThread;
    const uint first = chunk * chunk_tokens;
    const uint count = min(chunk_tokens, p.tokens - first);
    const float4 mean =
        p.pass == 0u ? float4(0.0f)
                     : reinterpret_cast<const device float4*>(statistics + 4u * p.vectors)[vector];
    // One 64-bit base for the chunk, 32-bit offsets within it.
    const device T4* rows = input + (ulong)first * p.vectors + vector;
    float4 sum = float4(0.0f);
    for (uint step = 0u; step < kTokensPerThread; ++step) {
        const uint token = lane + step * p.lanes;
        if (token < count) {
            const float4 value = float4(rows[token * p.vectors]);
            if (p.pass == 0u) {
                sum += value;
            } else {
                const float4 centered = value - mean;
                sum += centered * centered;
            }
        }
    }
    sums[thread_index] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Lanes pair up, lane l taking l + half's sum: the same vector, `half` lanes on.
    for (uint half_lanes = p.lanes / 2u; half_lanes > 0u; half_lanes /= 2u) {
        if (lane < half_lanes) {
            sums[thread_index] += sums[thread_index + half_lanes * p.vectors];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        reinterpret_cast<device float4*>(partials + chunk * (4u * p.vectors))[vector] =
            sums[vector];
    }
}

[[kernel]] void ltx_adain_partials(const device half* input [[buffer(kPartialsInput)]],
                                   const device float* statistics [[buffer(kPartialsStatistics)]],
                                   device float* partials [[buffer(kPartialsOutput)]],
                                   constant PartialsParams& p [[buffer(kPartialsParams)]],
                                   uint thread_index [[thread_index_in_threadgroup]],
                                   uint chunk [[threadgroup_position_in_grid]]) {
    threadgroup float4 sums[kThreads];
    channel_partials(reinterpret_cast<const device half4*>(input), statistics, partials, p, sums,
                     thread_index, chunk);
}

[[kernel]] void ltx_adain_partials_f32(const device float* input [[buffer(kPartialsInput)]],
                                       const device float* statistics
                                       [[buffer(kPartialsStatistics)]],
                                       device float* partials [[buffer(kPartialsOutput)]],
                                       constant PartialsParams& p [[buffer(kPartialsParams)]],
                                       uint thread_index [[thread_index_in_threadgroup]],
                                       uint chunk [[threadgroup_position_in_grid]]) {
    threadgroup float4 sums[kThreads];
    channel_partials(reinterpret_cast<const device float4*>(input), statistics, partials, p, sums,
                     thread_index, chunk);
}

// Threadgroup v sums channels 4v to 4v + 3 over every chunk, and writes their statistics.
[[kernel]] void ltx_adain_finalize(const device float* partials [[buffer(kFinalizePartials)]],
                                   device float* statistics [[buffer(kFinalizeStatistics)]],
                                   constant FinalizeParams& p [[buffer(kFinalizeParams)]],
                                   uint thread_index [[thread_index_in_threadgroup]],
                                   uint vector [[threadgroup_position_in_grid]]) {
    threadgroup float4 sums[kThreads];
    const device float4* columns = reinterpret_cast<const device float4*>(partials) + vector;
    const uint row_vectors = p.channels / 4u;
    float4 sum = float4(0.0f);
    for (uint chunk = thread_index; chunk < p.chunks; chunk += kThreads) {
        sum += columns[chunk * row_vectors];
    }
    sums[thread_index] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_threads = kThreads / 2u; half_threads > 0u; half_threads /= 2u) {
        if (thread_index < half_threads) {
            sums[thread_index] += sums[thread_index + half_threads];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (thread_index == 0u) {
        const float4 total = sums[0];
        device float4* stds = reinterpret_cast<device float4*>(statistics);
        device float4* means = reinterpret_cast<device float4*>(statistics + p.channels);
        if (p.pass == 0u) {
            means[vector] = metal::precise::divide(total, float4(p.tokens));
        } else {
            stds[vector] =
                metal::precise::sqrt(metal::precise::divide(total, float4(p.tokens - 1.0f)));
        }
    }
}

// One thread per four channels of a token: the reference's window mean, each reference token
// covering 2 x 2 of the latent's, less the latent's own window mean, over the same coordinates
// held to the frame's edges. The window's radius is held to kMaxRegionRadius.
[[kernel]] void ltx_adain_region_levels(const device half* latent [[buffer(kRegionLatent)]],
                                        const device half* reference [[buffer(kRegionReference)]],
                                        device float* output [[buffer(kRegionOutput)]],
                                        constant RegionParams& p [[buffer(kRegionParams)]],
                                        uint quad [[thread_position_in_grid]]) {
    if (quad >= p.quads) {
        return;
    }
    const uint vector = quad & (p.vectors - 1u);
    const uint token = quad / p.vectors;
    const uint frame_tokens = p.height * p.width;
    const uint frame = token / frame_tokens;
    const uint within = token - frame * frame_tokens;
    const int y = int(within / p.width);
    const int x = int(within - uint(y) * p.width);
    const uint reference_height = p.height / 2u, reference_width = p.width / 2u;
    const device half4* own =
        reinterpret_cast<const device half4*>(latent) + (ulong)frame * frame_tokens * p.vectors;
    const device half4* styled_by = reinterpret_cast<const device half4*>(reference) +
                                    (ulong)frame * reference_height * reference_width * p.vectors;
    const int radius = int(min(p.radius, uint(kMaxRegionRadius)));
    const int last_row = int(p.height) - 1, last_column = int(p.width) - 1;
    float4 own_sum = float4(0.0f), reference_sum = float4(0.0f);
    for (int dy = -radius; dy <= radius; ++dy) {
        const uint row = uint(clamp(y + dy, 0, last_row));
        for (int dx = -radius; dx <= radius; ++dx) {
            const uint column = uint(clamp(x + dx, 0, last_column));
            own_sum += float4(own[(row * p.width + column) * p.vectors + vector]);
            reference_sum += float4(
                styled_by[((row / 2u) * reference_width + column / 2u) * p.vectors + vector]);
        }
    }
    const float taps = float((2 * radius + 1) * (2 * radius + 1));
    reinterpret_cast<device float4*>(output)[quad] =
        metal::precise::divide(reference_sum - own_sum, float4(taps));
}

// In place, one thread per four channels of a token. Without `split`, styled = (x - mean)
// (r_std / std) + r_mean, then torch.lerp(x, styled, factor), all in FP32 and rounded once: below
// factor 0.5 that is x + factor (styled - x), from there styled - (1 - factor) (styled - x), as
// torch.lerp computes it, which extrapolates past 1; at factor 1 it is styled exactly. With
// `split`, the level and the spread each take a factor of their own: mean + factor (r_mean -
// mean) + (x - mean) (1 + spread (r_std / std - 1)), the same as the lerp when the two factors are
// equal. Then `region` times the region levels less their means is added.
[[kernel]] void ltx_adain_restyle(device half* latent [[buffer(kRestyleLatent)]],
                                  const device float* reference [[buffer(kRestyleReference)]],
                                  const device float* own [[buffer(kRestyleOwn)]],
                                  constant RestyleParams& p [[buffer(kRestyleParams)]],
                                  const device float* region [[buffer(kRestyleRegion)]],
                                  const device float* region_mean [[buffer(kRestyleRegionMean)]],
                                  uint quad [[thread_position_in_grid]]) {
    if (quad >= p.quads) {
        return;
    }
    const uint vector = quad & (p.vectors - 1u);
    const device float4* reference4 = reinterpret_cast<const device float4*>(reference);
    const device float4* own4 = reinterpret_cast<const device float4*>(own);
    const float4 scale = metal::precise::divide(reference4[vector], own4[vector]);
    const float4 shift = reference4[p.vectors + vector];
    const float4 mean = own4[p.vectors + vector];
    device half4* values = reinterpret_cast<device half4*>(latent) + quad;
    const float4 x = float4(*values);
    float4 y;
    if (p.split != 0u) {
        const float4 level = fma(float4(p.factor), shift - mean, mean);
        y = fma(x - mean, fma(float4(p.spread), scale - 1.0f, float4(1.0f)), level);
    } else {
        const float4 styled = fma(x - mean, scale, shift);
        if (p.factor < 0.5f) {
            y = fma(float4(p.factor), styled - x, x);
        } else {
            y = fma(float4(p.factor - 1.0f), styled - x, styled);
        }
    }
    if (p.region != 0.0f) {
        const float4 levels = reinterpret_cast<const device float4*>(region)[quad];
        const float4 centered =
            levels - reinterpret_cast<const device float4*>(region_mean)[p.vectors + vector];
        y = fma(float4(p.region), centered, y);
    }
    *values = half4(y);
}

// The anchored push (adain.hpp): the texture estimate, its upsampling, support and persistence,
// each token's factor, and the restyle at it.

namespace {

// smoothstep from `low` to `high`: v^2 (3 - 2 v), v = (x - low) / (high - low) held to [0, 1].
float ramp(float x, float low, float high) {
    const float v = clamp(metal::precise::divide(x - low, high - low), 0.0f, 1.0f);
    return v * v * (3.0f - 2.0f * v);
}

// The token `within` of a frame `width` tokens wide, as (row, column).
int2 position_of(uint within, uint width) {
    const uint row = within / width;
    return int2(int(row), int(within - row * width));
}

}  // namespace

// One SIMD group per token of the stage-1 latent, lane l taking channels 4l to 4l + 3: the box mean
// over the radius square around the token within its frame, the coordinates held to the frame's
// edges, summed in order and divided once; the three features against their coefficients; the
// lanes' sums added over the SIMD group; then the energy.
[[kernel]] void ltx_adain_texture_energy(const device half* latent [[buffer(kEnergyLatent)]],
                                         constant float* coefficients
                                         [[buffer(kEnergyCoefficients)]],
                                         device float* energy [[buffer(kEnergyOutput)]],
                                         constant EnergyParams& p [[buffer(kEnergyParams)]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint group [[threadgroup_position_in_grid]]) {
    const uint token = group * (uint(kThreads) / uint(kTextureLanes)) + simd;
    if (token >= p.tokens) {
        return;  // the whole SIMD group, so the sum below takes every lane of a token
    }
    const uint frame_tokens = p.height * p.width;
    const uint frame = token / frame_tokens;
    const int2 at = position_of(token - frame * frame_tokens, p.width);
    const device half4* rows = reinterpret_cast<const device half4*>(latent) +
                               (ulong)frame * frame_tokens * kTextureLanes + lane;
    const int radius = int(min(p.radius, uint(kMaxTextureRadius)));
    const int last_row = int(p.height) - 1, last_column = int(p.width) - 1;
    float4 sum = float4(0.0f);
    for (int dy = -radius; dy <= radius; ++dy) {
        const uint row = uint(clamp(at.x + dy, 0, last_row));
        for (int dx = -radius; dx <= radius; ++dx) {
            const uint column = uint(clamp(at.y + dx, 0, last_column));
            sum += float4(rows[(row * p.width + column) * kTextureLanes]);
        }
    }
    const float taps = float((2 * radius + 1) * (2 * radius + 1));
    const float4 box = metal::precise::divide(sum, float4(taps));
    const float4 x = float4(rows[(uint(at.x) * p.width + uint(at.y)) * kTextureLanes]);
    const float4 square = p.square_scale * min(x * x, float4(p.square_cap));
    const float4 distance = abs(x - box);
    const constant float4* c = reinterpret_cast<const constant float4*>(coefficients);
    const float own = dot(c[lane], x) + dot(c[kTextureLanes + lane], square) +
                      dot(c[2u * kTextureLanes + lane], distance);
    const float total = simd_sum(own);
    if (lane == 0u) {
        const float logit = clamp(total + p.bias, p.logit_low, p.logit_high);
        energy[token] = clamp(metal::precise::exp(logit) - p.floor, 0.0f, 1.0f);
    }
}

// One thread per token of the upscaled grid: its source token k = (row / 2, column / 2) and the
// neighbor on its side, k - 1 for an even coordinate and k + 1 for an odd one, held to the edges;
// a quarter of the way from k's value toward the neighbor's along the row, for k's row and the
// neighboring row, then between those, as fma(0.25, neighbor - own, own), exact at the edges.
[[kernel]] void ltx_adain_texture_upsample(const device float* energy [[buffer(kUpsampleEnergy)]],
                                           device float* upsampled [[buffer(kUpsampleOutput)]],
                                           constant UpsampleParams& p [[buffer(kUpsampleParams)]],
                                           uint token [[thread_position_in_grid]]) {
    if (token >= p.tokens) {
        return;
    }
    const uint frame_tokens = p.height * p.width;
    const uint frame = token / frame_tokens;
    const int2 at = position_of(token - frame * frame_tokens, p.width);
    const int source_height = int(p.height / 2u), source_width = int(p.width / 2u);
    const int row = at.x / 2, column = at.y / 2;
    const int other_row = clamp(row + ((at.x & 1) != 0 ? 1 : -1), 0, source_height - 1);
    const int other_column = clamp(column + ((at.y & 1) != 0 ? 1 : -1), 0, source_width - 1);
    const device float* source = energy + (ulong)frame * uint(source_height * source_width);
    const auto along = [&](int r) {
        const float own = source[r * source_width + column];
        return fma(0.25f, source[r * source_width + other_column] - own, own);
    };
    const float own_row = along(row);
    upsampled[token] = fma(0.25f, along(other_row) - own_row, own_row);
}

// One thread per token of the upscaled grid: q at the token and at each token of the radius square
// around it, the coordinates held to the frame's edges, summed in order and divided once.
[[kernel]] void ltx_adain_texture_support(const device float* energy [[buffer(kSupportEnergy)]],
                                          device float* support [[buffer(kSupportOutput)]],
                                          constant SupportParams& p [[buffer(kSupportParams)]],
                                          uint token [[thread_position_in_grid]]) {
    if (token >= p.tokens) {
        return;
    }
    const uint frame_tokens = p.height * p.width;
    const uint frame = token / frame_tokens;
    const int2 at = position_of(token - frame * frame_tokens, p.width);
    const device float* values = energy + (ulong)frame * frame_tokens;
    const int radius = int(min(p.radius, uint(kMaxTextureRadius)));
    const int last_row = int(p.height) - 1, last_column = int(p.width) - 1;
    float sum = 0.0f;
    for (int dy = -radius; dy <= radius; ++dy) {
        const uint row = uint(clamp(at.x + dy, 0, last_row));
        for (int dx = -radius; dx <= radius; ++dx) {
            const uint column = uint(clamp(at.y + dx, 0, last_column));
            sum += ramp(p.luma_scale * values[row * p.width + column], p.ramp_low, p.ramp_high);
        }
    }
    const float taps = float((2 * radius + 1) * (2 * radius + 1));
    const float broad = metal::precise::divide(sum, taps);
    const float q =
        ramp(p.luma_scale * values[uint(at.x) * p.width + uint(at.y)], p.ramp_low, p.ramp_high);
    support[token] = q * ramp(broad, p.support_low, p.support_high);
}

// One thread per token of the map: its support, at most the largest support of the radius square
// around it, within the frame, in the support's frame before and frame after where each exists;
// then its row of the map: the gate, 1 where it is above 0, the factor, 1 where it is 1.
[[kernel]] void ltx_adain_texture_map(const device float* support [[buffer(kMapSupport)]],
                                      device float* map [[buffer(kMapOutput)]],
                                      constant MapParams& p [[buffer(kMapParams)]],
                                      uint token [[thread_position_in_grid]]) {
    if (token >= p.tokens) {
        return;
    }
    const uint frame_tokens = p.height * p.width;
    const uint frame = token / frame_tokens;
    const uint within = token - frame * frame_tokens;
    const int2 at = position_of(within, p.width);
    const int radius = int(min(p.radius, uint(kMaxTextureRadius)));
    const uint own = frame + p.first;  // the support's frame
    float gate = support[(ulong)own * frame_tokens + within];
    for (int step = -1; step <= 1; step += 2) {
        const int other = int(own) + step;
        if (other < 0 || other >= int(p.frames)) {
            continue;
        }
        const device float* values = support + (ulong)uint(other) * frame_tokens;
        float largest = 0.0f;  // supports are at least 0
        for (int dy = -radius; dy <= radius; ++dy) {
            const int row = at.x + dy;
            if (row < 0 || row >= int(p.height)) {
                continue;
            }
            for (int dx = -radius; dx <= radius; ++dx) {
                const int column = at.y + dx;
                if (column >= 0 && column < int(p.width)) {
                    largest = max(largest, values[uint(row) * p.width + uint(column)]);
                }
            }
        }
        gate = min(gate, largest);
    }
    reinterpret_cast<device float4*>(map)[token] =
        float4(gate, gate > 0.0f ? 1.0f : 0.0f, fma(gate, p.rise, p.background),
               gate >= 1.0f ? 1.0f : 0.0f);
}

// ltx_adain_restyle without `split`, at each token's factor from the map in place of `factor`: the
// same arithmetic, the lerp's switch at 0.5 taken per token, so a map of one factor gives that
// restyle's bits. Then the region levels as there. The result goes to `output`, which may be the
// latent itself; each thread reads its own four values before it writes them.
[[kernel]] void ltx_adain_restyle_map(const device half* latent [[buffer(kRestyleLatent)]],
                                      const device float* reference [[buffer(kRestyleReference)]],
                                      const device float* own [[buffer(kRestyleOwn)]],
                                      constant RestyleParams& p [[buffer(kRestyleParams)]],
                                      const device float* region [[buffer(kRestyleRegion)]],
                                      const device float* region_mean
                                      [[buffer(kRestyleRegionMean)]],
                                      const device float* factors [[buffer(kMapRestyleFactors)]],
                                      device half* output [[buffer(kMapRestyleOutput)]],
                                      uint quad [[thread_position_in_grid]]) {
    if (quad >= p.quads) {
        return;
    }
    const uint vector = quad & (p.vectors - 1u);
    const float factor = reinterpret_cast<const device float4*>(factors)[quad / p.vectors].z;
    const device float4* reference4 = reinterpret_cast<const device float4*>(reference);
    const device float4* own4 = reinterpret_cast<const device float4*>(own);
    const float4 scale = metal::precise::divide(reference4[vector], own4[vector]);
    const float4 shift = reference4[p.vectors + vector];
    const float4 mean = own4[p.vectors + vector];
    const float4 x = float4(reinterpret_cast<const device half4*>(latent)[quad]);
    const float4 styled = fma(x - mean, scale, shift);
    float4 y;
    if (factor < 0.5f) {
        y = fma(float4(factor), styled - x, x);
    } else {
        y = fma(float4(factor - 1.0f), styled - x, styled);
    }
    if (p.region != 0.0f) {
        const float4 levels = reinterpret_cast<const device float4*>(region)[quad];
        const float4 centered =
            levels - reinterpret_cast<const device float4*>(region_mean)[p.vectors + vector];
        y = fma(float4(p.region), centered, y);
    }
    reinterpret_cast<device half4*>(output)[quad] = half4(y);
}
