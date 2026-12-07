// Query and key preparation for attention in one pass: weighted RMSNorm over the row, as
// rms_norm_weighted_fp32_opmath computes it, then, with position axes, split-half RoPE on each
// head, with each rotary angle computed in the kernel as one FP32 product, the value a table of
// FP32 angles holds: the token's scaled position on the pair's axis times the pair's frequency. The
// normalized values stay in FP32 through the rotation and round once on store, and no table is
// read.
#include <metal_stdlib>

#include "engine/kernels/rope.h"
#include "engine/kernels/threadgroup_sum.h"

using namespace metal;
using namespace kinomtl::kernels::rope;
using kinomtl::kernels::threadgroup_sum;

constant uint FEATURE_DIM [[function_constant(kFeatureDimConstant)]];
constant uint HALF [[function_constant(kHalfConstant)]];
constant uint AXES [[function_constant(kAxesConstant)]];
constant uint PAIR_VECTORS [[function_constant(kPairVectorsConstant)]];

// One threadgroup per row. A pair vector is 4 consecutive pairs of one head: features
// head * 2 HALF + i to i + 3 and their partners HALF later. Each thread holds PAIR_VECTORS of
// them, vector v of thread lid being the row's pair vector lid + v * threads, so the row is read
// once.
[[kernel]] void rms_norm_rope(
    const device half* input [[buffer(kInput)]], device half* output [[buffer(kOutput)]],
    const device half* weight [[buffer(kWeight)]],
    const device float* positions [[buffer(kPositions)]],
    const device float* grid [[buffer(kGrid)]], const constant Params& p [[buffer(kParams)]],
    uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[32];
    const uint chunks_per_head = HALF / 4u;
    const uint pair_vectors = FEATURE_DIM / 8u;
    const device half* x = input + ulong(row) * FEATURE_DIM;
    float4 first[kMaxPairVectors];
    float4 second[kMaxPairVectors];
    float sum_squares = 0.0f;
    for (uint v = 0u; v < PAIR_VECTORS; ++v) {
        const uint vector = lid + v * threads;
        first[v] = float4(0.0f);
        second[v] = float4(0.0f);
        if (vector < pair_vectors) {
            const uint head = vector / chunks_per_head;
            const uint at = head * 2u * HALF + (vector - head * chunks_per_head) * 4u;
            first[v] = float4(*reinterpret_cast<const device half4*>(x + at));
            second[v] = float4(*reinterpret_cast<const device half4*>(x + at + HALF));
        }
        for (uint j = 0u; j < 4u; ++j) {
            sum_squares = fma(first[v][j], first[v][j], sum_squares);
            sum_squares = fma(second[v][j], second[v][j], sum_squares);
        }
    }
    const float total = threadgroup_sum(sum_squares, partials, simd_lane, simd_group, threads);
    const float inverse_rms = precise::rsqrt(total / float(FEATURE_DIM) + p.eps);

    const device float* position = positions + ulong(row) * p.position_stride;
    device half* out = output + ulong(row) * FEATURE_DIM;
    for (uint v = 0u; v < PAIR_VECTORS; ++v) {
        const uint vector = lid + v * threads;
        if (vector >= pair_vectors) {
            continue;
        }
        const uint head = vector / chunks_per_head;
        const uint i = (vector - head * chunks_per_head) * 4u;
        const uint at = head * 2u * HALF + i;
        const float4 w_first = float4(*reinterpret_cast<const device half4*>(weight + at));
        const float4 w_second = float4(*reinterpret_cast<const device half4*>(weight + at + HALF));
        const float4 n_first = first[v] * inverse_rms * w_first;
        const float4 n_second = second[v] * inverse_rms * w_second;
        float4 c = float4(1.0f);
        float4 s = float4(0.0f);
        // With no axes the row is only normalized: the text cross-attention's queries and keys.
        for (uint j = 0u; AXES != 0u && j < 4u; ++j) {
            const uint pair = head * HALF + i + j;
            if (pair >= p.padding) {
                const uint k = pair - p.padding;
                const uint g = k / AXES;
                const float angle = position[k - g * AXES] * grid[g];
                float cosine;
                s[j] = precise::sincos(angle, cosine);
                c[j] = cosine;
            }
        }
        const float4 rotated_first = n_first * c - n_second * s;
        const float4 rotated_second = n_first * s + n_second * c;
        *reinterpret_cast<device half4*>(out + at) = half4(rotated_first);
        *reinterpret_cast<device half4*>(out + at + HALF) = half4(rotated_second);
    }
}
