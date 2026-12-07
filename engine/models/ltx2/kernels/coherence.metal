// Temporal coherence, Enhance-A-Video's cross-frame intensity (coherence.hpp): per head and grid
// position, the softmax over latent frames of each frame's query against the keys at that position
// within its window, and the mean weight each frame puts on the others; then their mean over the
// grid, the gain it gives, and the gate rows times that gain. Each threadgroup's sums run in a
// fixed order and the final sum in a fixed tree, so a run's numbers are the same every time. FP32
// from the F16 rows, safe math.
#include <metal_stdlib>

#include "engine/models/ltx2/kernels/coherence.h"

using namespace metal;
using namespace kinomtl::ltx2::coherence;

namespace {

// The logit of a query row against a key row, each 32 half4 of one head: their dot product in
// FP32, summed in order over the 32 quads, times `scale`.
float logit_of(const threadgroup half4* query, const device half4* key, float scale) {
    float sum = 0.0f;
    for (uint d = 0u; d < kHeadDim / 4u; ++d) {
        sum += dot(float4(query[d]), float4(key[d]));
    }
    return sum * scale;
}

}  // namespace

// Threadgroup (head, position). Each SIMD group takes its query frames in order: the query row into
// threadgroup memory, then two passes over its window's key frames, read from the device, a lane
// per frame: the largest logit and the diagonal's, then the other frames' exponentials from the
// logits computed again, so no window is too long for the registers. 1 - A_ii is taken as the
// window's off-diagonal sum over the whole, which keeps its digits when the diagonal dominates.
[[kernel]] void ltx_coherence_partials(const device half* queries [[buffer(kPartialsQueries)]],
                                       const device half* keys [[buffer(kPartialsKeys)]],
                                       device float* partials [[buffer(kPartialsOutput)]],
                                       constant PartialsParams& p [[buffer(kPartialsParams)]],
                                       uint thread_index [[thread_index_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint kGroups = kThreads / 32u;
    threadgroup half4 query_rows[kGroups][kHeadDim / 4u];
    threadgroup float sums[kGroups];
    const uint head = group.x;
    const uint position = group.y;
    // In half4 units: frame f's row of this head is f x frame_stride on from `first`.
    const ulong quads = p.row / 4u;
    const ulong first = (ulong)position * quads + (ulong)head * (kHeadDim / 4u);
    const ulong frame_stride = (ulong)p.positions * quads;
    const device half4* q4 = reinterpret_cast<const device half4*>(queries) + first;
    const device half4* k4 = reinterpret_cast<const device half4*>(keys) + first;
    float window_sum = 0.0f;
    for (uint i = simd; i < p.frames; i += kGroups) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        query_rows[simd][lane] = q4[i * frame_stride + lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The window, n = span frames from low: centered on i, or the clip's first or last n near
        // its ends, so every window holds n frames, at least 2, and high - low is n - 1.
        const uint half_span = p.span / 2u;
        const uint low = min(i > half_span ? i - half_span : 0u, p.frames - p.span);
        const uint high = low + p.span - 1u;
        float largest = -INFINITY;
        float diagonal = 0.0f;
        for (uint c = low / 32u; c <= high / 32u; ++c) {
            const uint j = c * 32u + lane;
            if (j >= low && j <= high) {
                const float logit = logit_of(query_rows[simd], k4 + j * frame_stride, p.scale);
                largest = max(largest, logit);
                diagonal += j == i ? logit : 0.0f;
            }
        }
        // One lane holds the diagonal, the rest 0: the sum is exact.
        largest = simd_max(largest);
        diagonal = simd_sum(diagonal);
        float off = 0.0f;
        for (uint c = low / 32u; c <= high / 32u; ++c) {
            const uint j = c * 32u + lane;
            if (j >= low && j <= high && j != i) {
                off += exp(logit_of(query_rows[simd], k4 + j * frame_stride, p.scale) - largest);
            }
        }
        off = simd_sum(off);
        // (1 - A_ii) / (n - 1).
        window_sum += off / (off + exp(diagonal - largest)) / float(high - low);
    }
    // Each SIMD group's sum is uniform over its lanes; lane 0's stands for it.
    if (lane == 0u) {
        sums[simd] = window_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0u) {
        float total = sums[0];
        for (uint g = 1u; g < kGroups; ++g) {
            total += sums[g];
        }
        partials[position * p.heads + head] = total;
    }
}

// One threadgroup: the partials summed in a fixed order, the CFI and the gain into the record, then
// every timestep's gate row into `scaled`, times the gain.
[[kernel]] void ltx_coherence_finalize(const device float* partials [[buffer(kFinalizePartials)]],
                                       const device float* gate [[buffer(kFinalizeGate)]],
                                       device float* scaled [[buffer(kFinalizeScaled)]],
                                       device float* record [[buffer(kFinalizeRecord)]],
                                       constant FinalizeParams& p [[buffer(kFinalizeParams)]],
                                       uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup float sums[kFinalizeThreads];
    threadgroup float shared_gain[1];
    float sum = 0.0f;
    for (uint at = thread_index; at < p.count; at += kFinalizeThreads) {
        sum += partials[at];
    }
    sums[thread_index] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_threads = kFinalizeThreads / 2u; half_threads > 0u; half_threads /= 2u) {
        if (thread_index < half_threads) {
            sums[thread_index] += sums[thread_index + half_threads];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (thread_index == 0u) {
        const float cfi = sums[0] / p.divisor;
        const float gain = max(1.0f, p.factor * cfi);
        record[0] = cfi;
        record[1] = gain;
        shared_gain[0] = gain;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gain = shared_gain[0];
    for (uint at = thread_index; at < p.timesteps * p.width; at += kFinalizeThreads) {
        const uint t = at / p.width;
        scaled[at] = gain * gate[t * p.gate_stride + (at - t * p.width)];
    }
}
