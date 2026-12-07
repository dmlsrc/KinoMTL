// LTX's modulation kernels: the transformer's AdaLN (RMSNorm without a weight, then a scale and a
// shift), the output head's LayerNorm without affine parameters then a scale and a shift, plain
// modulation, the modulation rows a block reads (a table row plus the timestep embedding's), and
// the attention head gate, each computed in FP32 and rounded once on store; and the diffusion
// decoder's AdaLN, a weighted RMSNorm rounded to FP16, then modulated in FP16 steps.
#include <metal_stdlib>

#include "engine/kernels/threadgroup_sum.h"
#include "engine/models/ltx2/kernels/modulation.h"

using namespace metal;
using namespace kinomtl::ltx2::modulation;

constant uint FEATURE_DIM [[function_constant(kFeatureDimConstant)]];
constant uint NORMALIZE [[function_constant(kNormalizeConstant)]];
constant uint INDEXED [[function_constant(kIndexedConstant)]];
constant uint VECTORS [[function_constant(kVectorsConstant)]];
constant uint ROWS [[function_constant(kRowsConstant)]];

using kinomtl::kernels::threadgroup_sum;

// The sum of every row thread's `value`: a simdgroup's with ROWS rows a threadgroup, which need
// no barrier, or the threadgroup's.
inline float row_sum(float value, threadgroup float* partials, uint simd_lane, uint simd_group,
                     uint threads) {
    return ROWS > 1u ? simd_sum(value)
                     : threadgroup_sum(value, partials, simd_lane, simd_group, threads);
}

// out = norm(x) * (1 + scale) + shift, norm(x) being x unchanged (kNoNorm),
// x * rsqrt(mean(x^2) + eps) (kRmsNorm) or (x - mean(x)) * rsqrt(var(x) + eps) (kLayerNorm, the
// variance about the mean, from the row a second time); or, with kWeightedRmsNorm, the weighted
// RMSNorm rounded to FP16 and modulated in FP16 steps. One threadgroup per row, or with ROWS above
// 1 one simdgroup per row and ROWS rows a threadgroup. Each of a row's threads holds VECTORS
// 4-element vectors of it, vector v of thread lid at feature 4 * (lid + v * threads), so the row
// is read once; the FP16 output may be an FP16 input. X is half4, or float4 for the transformer's
// F32 hidden states.
template <typename X>
[[kernel]] void ltx_modulate(
    const device X* input [[buffer(kInput)]], device half4* output [[buffer(kOutput)]],
    const device float4* scale [[buffer(kScale)]], const device float4* shift [[buffer(kShift)]],
    const device uint* token_rows [[buffer(kTokenRows)]],
    const constant ModulateParams& p [[buffer(kParams)]],
    const device half4* weight [[buffer(kWeight)]], uint group [[threadgroup_position_in_grid]],
    uint thread_in_group [[thread_position_in_threadgroup]],
    uint group_threads [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float first_partials[32];
    threadgroup float second_partials[32];
    // With simdgroup rows a past-the-end row's simdgroup leaves at once: no barrier waits for it.
    const uint row = ROWS > 1u ? group * ROWS + simd_group : group;
    if (ROWS > 1u && row >= p.rows) {
        return;
    }
    const uint lid = ROWS > 1u ? simd_lane : thread_in_group;
    const uint threads = ROWS > 1u ? 32u : group_threads;
    const uint vectors_per_row = FEATURE_DIM / 4u;
    const device X* x = input + ulong(row) * vectors_per_row;
    float4 values[kMaxVectors];
    float sum = 0.0f;
    float sum_squares = 0.0f;
    for (uint v = 0u; v < VECTORS; ++v) {
        const uint index = lid + v * threads;
        values[v] = index < vectors_per_row ? float4(x[index]) : float4(0.0f);
        sum += (values[v].x + values[v].y) + (values[v].z + values[v].w);
        sum_squares = fma(values[v].x, values[v].x, sum_squares);
        sum_squares = fma(values[v].y, values[v].y, sum_squares);
        sum_squares = fma(values[v].z, values[v].z, sum_squares);
        sum_squares = fma(values[v].w, values[v].w, sum_squares);
    }
    float center = 0.0f;
    float inverse = 1.0f;
    if (NORMALIZE == kRmsNorm || NORMALIZE == kWeightedRmsNorm) {
        const float total = row_sum(sum_squares, first_partials, simd_lane, simd_group, threads);
        inverse = precise::rsqrt(total / float(FEATURE_DIM) + p.eps);
    } else if (NORMALIZE == kLayerNorm) {
        center = row_sum(sum, first_partials, simd_lane, simd_group, threads) / float(FEATURE_DIM);
        float deviations = 0.0f;
        for (uint v = 0u; v < VECTORS; ++v) {
            if (lid + v * threads < vectors_per_row) {
                const float4 d = values[v] - center;
                deviations += dot(d, d);
            }
        }
        const float variance =
            row_sum(deviations, second_partials, simd_lane, simd_group, threads) /
            float(FEATURE_DIM);
        inverse = precise::rsqrt(variance + p.eps);
    }
    const ulong at = ulong(INDEXED != 0u ? token_rows[row] : 0u) * (p.row_stride / 4u);
    const device float4* s = scale + at;
    const device float4* h = shift + at;
    device half4* out = output + ulong(row) * vectors_per_row;
    for (uint v = 0u; v < VECTORS; ++v) {
        const uint index = lid + v * threads;
        if (index >= vectors_per_row) {
            continue;
        }
        if (NORMALIZE == kWeightedRmsNorm) {
            // Each step rounds to FP16 apart, so no step may fuse with the next.
            const half4 normalized = half4(values[v] * inverse * float4(weight[index]));
            const half4 scale1p = 1.0h + half4(s[index]);
            const half4 scaled = normalized * scale1p;
            out[index] = scaled + half4(h[index]);
        } else {
            out[index] = half4(fma((values[v] - center) * inverse, 1.0f + s[index], h[index]));
        }
    }
}

template [[host_name("ltx_modulate")]] [[kernel]] decltype(ltx_modulate<half4>) ltx_modulate<half4>;
template [[host_name(
    "ltx_modulate_f32")]] [[kernel]] decltype(ltx_modulate<float4>) ltx_modulate<float4>;

// x[row] += embedding over the rows of two ranges, one thread per 4-element vector, in place: the
// keyframe marker LTX-2.5 adds after the patchify projection. The sum is taken in F32 and stored
// in x's type, F32 or F16.
template <typename T4>
[[kernel]] void ltx_keyframe_marker(device T4* x [[buffer(kOutput)]],
                                    const device half4* embedding [[buffer(kEmbedding)]],
                                    const constant MarkerParams& p [[buffer(kParams)]],
                                    uint2 position [[thread_position_in_grid]]) {
    const uint vector = position.x, i = position.y;
    const uint vectors = p.width / 4u;
    if (vector >= vectors || i >= p.count_a + p.count_b) {
        return;
    }
    const uint row = i < p.count_a ? p.first_a + i : p.first_b + (i - p.count_a);
    const ulong index = ulong(row) * vectors + vector;
    x[index] = T4(float4(x[index]) + float4(embedding[vector]));
}

template [[host_name("ltx_keyframe_marker_f16")]] [[kernel]] decltype(ltx_keyframe_marker<half4>)
    ltx_keyframe_marker<half4>;
template [[host_name("ltx_keyframe_marker_f32")]] [[kernel]] decltype(ltx_keyframe_marker<float4>)
    ltx_keyframe_marker<float4>;

// out[r][k][n] = table[k][n] + embedding[r][first + k * step][n]: a block's modulation rows for
// each of the step's distinct timesteps, one thread per value.
template <typename E>
[[kernel]] void ltx_modulation_rows(const device float* table [[buffer(kTable)]],
                                    const device E* embedding [[buffer(kEmbedding)]],
                                    device float* output [[buffer(kOutput)]],
                                    const constant RowsParams& p [[buffer(kParams)]],
                                    uint3 position [[thread_position_in_grid]]) {
    const uint n = position.x, k = position.y, r = position.z;
    if (n >= p.width || k >= p.count || r >= p.rows) {
        return;
    }
    const float added =
        float(embedding[(ulong(r) * p.embedding_count + p.first + k * p.step) * p.width + n]);
    output[(ulong(r) * p.count + k) * p.width + n] = table[ulong(k) * p.width + n] + added;
}

template [[host_name("ltx_modulation_rows_half")]] [[kernel]] decltype(ltx_modulation_rows<half>)
    ltx_modulation_rows<half>;
template [[host_name("ltx_modulation_rows_float")]] [[kernel]] decltype(ltx_modulation_rows<float>)
    ltx_modulation_rows<float>;

// out[t][h * head_dim + i] = x[t][h * head_dim + i] * 2 * sigmoid(logits[t][h]), one thread per
// 4-element vector (head_dim a multiple of 4); the output may be the input.
[[kernel]] void ltx_head_gate(const device half4* input [[buffer(kInput)]],
                              device half4* output [[buffer(kOutput)]],
                              const device half* logits [[buffer(kLogits)]],
                              const constant GateParams& p [[buffer(kParams)]],
                              uint2 position [[thread_position_in_grid]]) {
    const uint vector = position.x, token = position.y;
    const uint vectors = p.heads * p.head_dim / 4u;
    if (vector >= vectors || token >= p.rows) {
        return;
    }
    const uint head = vector * 4u / p.head_dim;
    const float logit = float(logits[ulong(token) * p.logit_row_stride + head]);
    const float gate = 2.0f / (1.0f + precise::exp(-logit));
    const ulong index = ulong(token) * vectors + vector;
    output[index] = half4(float4(input[index]) * gate);
}
