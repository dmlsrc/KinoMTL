// The duration head's kernels (duration.hpp): a vector added to a run of rows, the pooling
// attention of one learned query over every token, and the tail from the pooled vector to the
// seconds. Every sum and function runs in FP32, the functions precise, each sum in a fixed order.
#include <metal_stdlib>

#include "engine/models/ltx2/kernels/duration.h"

using namespace metal;
using namespace kinomtl::ltx2::duration;

namespace {

constant constexpr uint kSimdgroups = kThreads / 32u;

// Every thread's `value` summed, each simdgroup's sum and then theirs in order, given to every
// thread. `partials` holds kSimdgroups floats; the barriers order what the threads wrote before
// against what they read after.
float threadgroup_sum(float value, threadgroup float* partials, uint lane, uint group) {
    value = simd_sum(value);
    if (lane == 0u) {
        partials[group] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < kSimdgroups; ++g) {
        total += partials[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// The largest of every thread's `value`, likewise.
float threadgroup_max(float value, threadgroup float* partials, uint lane, uint group) {
    value = simd_max(value);
    if (lane == 0u) {
        partials[group] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float largest = partials[0];
    for (uint g = 1u; g < kSimdgroups; ++g) {
        largest = max(largest, partials[g]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return largest;
}

// The scaled score of token `t` against the head's query: its key's dot product with the query in
// column order, then the scale.
float token_score(const threadgroup float* head_query, const device float* keys_values, uint t,
                  uint stride, uint first, uint head_width, float scale) {
    const device float* key = keys_values + t * stride + first;
    float dot = 0.0f;
    for (uint d = 0u; d < head_width; ++d) {
        dot = fma(head_query[d], key[d], dot);
    }
    return dot * scale;
}

}  // namespace

// A thread per element of the run.
[[kernel]] void kinomtl_duration_add_rows(device float* matrix [[buffer(kAddRowsMatrix)]],
                                          const device float* vector [[buffer(kAddRowsVector)]],
                                          const constant AddRowsParams& params
                                          [[buffer(kAddRowsParams)]],
                                          uint2 at [[thread_position_in_grid]]) {
    if (at.x >= params.width || at.y >= params.rows) {
        return;
    }
    const uint index = (params.first + at.y) * params.width + at.x;
    matrix[index] += vector[at.x];
}

// A threadgroup for each head: its query from the learned token, its scaled score against each
// token's key, their softmax, and the values' weighted sum. Each score is computed twice, for the
// largest and then kThreads tokens at a time for their weights, so threadgroup memory holds one
// chunk's weights rather than every token's: 3,104 bytes, which Metal's Shader Validation can still
// run, since it doubles a kernel's threadgroup memory. Every sum keeps the order it would have
// over weights kept for all tokens.
[[kernel]] void kinomtl_duration_pool(const device float* query [[buffer(kPoolQuery)]],
                                      const device float* query_weight [[buffer(kPoolQueryWeight)]],
                                      const device float* query_bias [[buffer(kPoolQueryBias)]],
                                      const device float* keys_values [[buffer(kPoolKeysValues)]],
                                      device float* output [[buffer(kPoolOutput)]],
                                      const constant PoolParams& params [[buffer(kPoolParams)]],
                                      uint head [[threadgroup_position_in_grid]],
                                      uint lid [[thread_position_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float head_query[kThreads];
    threadgroup float chunk[kThreads];
    threadgroup float partials[kThreads];
    threadgroup float simd_partials[kSimdgroups];
    const uint first = head * params.head_width;
    if (lid < params.head_width) {
        const device float* row = query_weight + (first + lid) * params.width;
        float sum = 0.0f;
        for (uint k = 0u; k < params.width; ++k) {
            sum = fma(row[k], query[k], sum);
        }
        head_query[lid] = sum + query_bias[first + lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint stride = 2u * params.width;
    float largest = -INFINITY;
    for (uint t = lid; t < params.tokens; t += kThreads) {
        const float score =
            token_score(head_query, keys_values, t, stride, first, params.head_width, params.scale);
        largest = max(largest, score);
    }
    largest = threadgroup_max(largest, simd_partials, lane, group);

    // For each chunk of kThreads tokens from `base`, thread lid weights token base + lid into
    // `chunk`, adding it to its total, and then sums its column, lid % head_width, over every
    // parts-th token of the chunk from lid / head_width. Since parts divides kThreads, the chunks
    // in turn give each thread the tokens, and the order, of every parts-th token from
    // lid / head_width; the parts then in order.
    const uint column = lid % params.head_width;
    const uint part = lid / params.head_width;
    const uint parts = kThreads / params.head_width;
    float total = 0.0f;
    float sum = 0.0f;
    for (uint base = 0u; base < params.tokens; base += kThreads) {
        if (base + lid < params.tokens) {
            const float score = token_score(head_query, keys_values, base + lid, stride, first,
                                            params.head_width, params.scale);
            const float weight = precise::exp(score - largest);
            chunk[lid] = weight;
            total += weight;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = min(params.tokens - base, uint(kThreads));
        for (uint i = part; i < count; i += parts) {
            sum = fma(chunk[i], keys_values[(base + i) * stride + params.width + first + column],
                      sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    total = threadgroup_sum(total, simd_partials, lane, group);
    partials[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < params.head_width) {
        float attended = 0.0f;
        for (uint p = 0u; p < parts; ++p) {
            attended += partials[p * params.head_width + lid];
        }
        output[first + lid] = attended / total;
    }
}

// One threadgroup: the output projection, the hidden layer with tanh GELU, the output and its
// exponential.
[[kernel]] void kinomtl_duration_tail(const device float* pooled [[buffer(kTailPooled)]],
                                      const device float* out_weight [[buffer(kTailOutWeight)]],
                                      const device float* out_bias [[buffer(kTailOutBias)]],
                                      const device float* hidden_weight
                                      [[buffer(kTailHiddenWeight)]],
                                      const device float* hidden_bias [[buffer(kTailHiddenBias)]],
                                      const device float* last_weight [[buffer(kTailLastWeight)]],
                                      const device float* last_bias [[buffer(kTailLastBias)]],
                                      device float* result [[buffer(kTailResult)]],
                                      const constant TailParams& params [[buffer(kTailParams)]],
                                      uint lid [[thread_position_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float projected[kThreads];
    threadgroup float simd_partials[kSimdgroups];
    if (lid < params.width) {
        const device float* row = out_weight + lid * params.width;
        float sum = 0.0f;
        for (uint k = 0u; k < params.width; ++k) {
            sum = fma(row[k], pooled[k], sum);
        }
        projected[lid] = sum + out_bias[lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float term = 0.0f;
    if (lid < params.hidden) {
        const device float* row = hidden_weight + lid * params.width;
        float sum = 0.0f;
        for (uint k = 0u; k < params.width; ++k) {
            sum = fma(row[k], projected[k], sum);
        }
        const float x = sum + hidden_bias[lid];
        // Tanh GELU as PyTorch's approximate="tanh" writes it.
        const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
        term = last_weight[lid] * (0.5f * x * (1.0f + precise::tanh(inner)));
    }
    const float log_seconds = threadgroup_sum(term, simd_partials, lane, group) + last_bias[0];
    if (lid == 0u) {
        result[0] = log_seconds;
        result[1] = precise::exp(log_seconds);
    }
}
