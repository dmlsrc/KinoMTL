// Gemma 4's kernels, for LTX-2.5's text encoder: its weighted RMSNorm from FP32 or FP16 hidden
// states, the post-norms that add a sub-layer's normalized output to the residual stream and scale
// it, the per-token, per-layer normalization of the 49 states into the feature projection's
// layout, and causal grouped-query attention at its 256- and 512-wide heads. Each computes in
// FP32 and rounds once on store.
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

#include "engine/kernels/threadgroup_sum.h"
#include "engine/models/ltx2/kernels/gemma.h"

using namespace metal;
using namespace kinomtl::ltx2::gemma;

constant uint FEATURE_DIM [[function_constant(kFeatureDimConstant)]];
constant uint VECTORS [[function_constant(kVectorsConstant)]];
constant uint HEAD_DIM [[function_constant(kHeadDimConstant)]];
constant uint HEADS [[function_constant(kHeadsConstant)]];
constant uint KV_HEADS [[function_constant(kKvHeadsConstant)]];

using kinomtl::kernels::threadgroup_sum;

// A row's 4-element vectors into registers, VECTORS per thread, vector v of thread lid being
// lid + v * threads; returns their sum of squares over the threadgroup.
template <typename X>
static float load_row(const device X* x, thread float4* values, threadgroup float* partials,
                      uint lid, uint threads, uint simd_lane, uint simd_group) {
    const uint vectors_per_row = FEATURE_DIM / 4u;
    float sum_squares = 0.0f;
    for (uint v = 0u; v < VECTORS; ++v) {
        const uint index = lid + v * threads;
        values[v] = index < vectors_per_row ? float4(x[index]) : float4(0.0f);
        sum_squares = fma(values[v].x, values[v].x, sum_squares);
        sum_squares = fma(values[v].y, values[v].y, sum_squares);
        sum_squares = fma(values[v].z, values[v].z, sum_squares);
        sum_squares = fma(values[v].w, values[v].w, sum_squares);
    }
    return threadgroup_sum(sum_squares, partials, simd_lane, simd_group, threads);
}

// out = x / sqrt(mean(x^2) + eps) * w, one threadgroup per row: Gemma's input, pre-feed-forward
// and final norms. X and Y are half4 or float4.
template <typename X, typename Y>
[[kernel]] void gemma_norm(const device X* input [[buffer(kInput)]],
                           device Y* output [[buffer(kOutput)]],
                           const device float4* weight [[buffer(kWeight)]],
                           const constant NormParams& p [[buffer(kParams)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lid [[thread_position_in_threadgroup]],
                           uint threads [[threads_per_threadgroup]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[32];
    const uint vectors_per_row = FEATURE_DIM / 4u;
    float4 values[kMaxVectors];
    const float total = load_row(input + ulong(row) * vectors_per_row, values, partials, lid,
                                 threads, simd_lane, simd_group);
    const float inverse = precise::rsqrt(total / float(FEATURE_DIM) + p.eps);
    device Y* out = output + ulong(row) * vectors_per_row;
    for (uint v = 0u; v < VECTORS; ++v) {
        const uint index = lid + v * threads;
        if (index < vectors_per_row) {
            out[index] = Y(values[v] * inverse * weight[index]);
        }
    }
}

template [[host_name("gemma_norm_f32_f16")]] [[kernel]] decltype(gemma_norm<float4, half4>)
    gemma_norm<float4, half4>;
template [[host_name("gemma_norm_f32_f32")]] [[kernel]] decltype(gemma_norm<float4, float4>)
    gemma_norm<float4, float4>;
template [[host_name(
    "gemma_norm_f16_f16")]] [[kernel]] decltype(gemma_norm<half4, half4>) gemma_norm<half4, half4>;

// out = (residual + y / sqrt(mean(y^2) + eps) * w) * scale, one threadgroup per row: a post-norm
// adding a sub-layer's F32 output y to the residual stream, and the layer's scalar after the
// feed-forward's. R, the stream's type, is float4 or half4; the output may be the residual.
template <typename R>
[[kernel]] void gemma_residual_norm(
    const device float4* input [[buffer(kInput)]], const device R* residual [[buffer(kResidual)]],
    device R* output [[buffer(kOutput)]], const device float4* weight [[buffer(kWeight)]],
    const constant NormParams& p [[buffer(kParams)]], uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[32];
    const uint vectors_per_row = FEATURE_DIM / 4u;
    float4 values[kMaxVectors];
    const float total = load_row(input + ulong(row) * vectors_per_row, values, partials, lid,
                                 threads, simd_lane, simd_group);
    const float inverse = precise::rsqrt(total / float(FEATURE_DIM) + p.eps);
    const device R* r = residual + ulong(row) * vectors_per_row;
    device R* out = output + ulong(row) * vectors_per_row;
    for (uint v = 0u; v < VECTORS; ++v) {
        const uint index = lid + v * threads;
        if (index < vectors_per_row) {
            out[index] = R((float4(r[index]) + values[v] * inverse * weight[index]) * p.scale);
        }
    }
}

template [[host_name("gemma_residual_norm_f32")]] [[kernel]] decltype(gemma_residual_norm<float4>)
    gemma_residual_norm<float4>;
template [[host_name("gemma_residual_norm_f16")]] [[kernel]] decltype(gemma_residual_norm<half4>)
    gemma_residual_norm<half4>;

// inverse[row] = 1 / sqrt(mean(states[row]^2) + eps) for each row of the states, [layers * tokens,
// width] row-major: the feature projection's unweighted RMSNorm, one threadgroup per row.
template <typename S>
[[kernel]] void gemma_inverse_rms(const device S* states [[buffer(kInput)]],
                                  device float* inverse [[buffer(kInverse)]],
                                  const constant NormParams& p [[buffer(kParams)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint lid [[thread_position_in_threadgroup]],
                                  uint threads [[threads_per_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[32];
    float4 values[kMaxVectors];
    const float total = load_row(states + ulong(row) * (FEATURE_DIM / 4u), values, partials, lid,
                                 threads, simd_lane, simd_group);
    if (lid == 0u) {
        inverse[row] = precise::rsqrt(total / float(FEATURE_DIM) + p.eps);
    }
}

template [[host_name("gemma_inverse_rms_f32")]] [[kernel]] decltype(gemma_inverse_rms<float4>)
    gemma_inverse_rms<float4>;
template [[host_name("gemma_inverse_rms_f16")]] [[kernel]] decltype(gemma_inverse_rms<half4>)
    gemma_inverse_rms<half4>;

// The projection's features, one thread per (feature h, token t): every layer's state at (t, h),
// normalized, scaled for each stream and written to its features at h * layers + l, the order of
// the states stacked on a last axis and flattened. A thread's writes are contiguous, and so are
// neighboring threads'.
template <typename S>
[[kernel]] void gemma_features(const device S* states [[buffer(kInput)]],
                               const device float* inverse [[buffer(kInverse)]],
                               device half* video [[buffer(kVideo)]],
                               device half* audio [[buffer(kAudio)]],
                               const constant FeatureParams& p [[buffer(kParams)]],
                               uint2 position [[thread_position_in_grid]]) {
    const uint h = position.x, t = position.y;
    if (h >= p.width || t >= p.tokens) {
        return;
    }
    const ulong out = (ulong(t) * p.width + h) * p.layers;
    for (uint l = 0u; l < p.layers; ++l) {
        const ulong row = ulong(l) * p.tokens + t;
        const float value = float(states[row * p.width + h]) * inverse[row];
        video[out + l] = half(value * p.video_scale);
        audio[out + l] = half(value * p.audio_scale);
    }
}

template [[host_name(
    "gemma_features_f32")]] [[kernel]] decltype(gemma_features<float>) gemma_features<float>;
template [[host_name(
    "gemma_features_f16")]] [[kernel]] decltype(gemma_features<half>) gemma_features<half>;

typedef simdgroup_matrix<float, 8, 8> matrix8;

// d += a b over 8x8 fragments, each given as the two elements this lane holds of it.
static float2 multiply_add(float2 a, float2 b, float2 d) {
    matrix8 am, bm, dm;
    reinterpret_cast<thread float2&>(am.thread_elements()) = a;
    reinterpret_cast<thread float2&>(bm.thread_elements()) = b;
    reinterpret_cast<thread float2&>(dm.thread_elements()) = d;
    simdgroup_multiply_accumulate(dm, am, bm, dm);
    return reinterpret_cast<thread float2&>(dm.thread_elements());
}

// The largest and the sum over a fragment row, whose 8 columns four lanes hold, two each: lanes
// l, l ^ 1, l ^ 8 and l ^ 9.
static float row_max(float value) {
    value = max(value, simd_shuffle_xor(value, ushort(1)));
    return max(value, simd_shuffle_xor(value, ushort(8)));
}

static float row_total(float value) {
    value += simd_shuffle_xor(value, ushort(1));
    return value + simd_shuffle_xor(value, ushort(8));
}

// Causal grouped-query attention: softmax(scale Q K^T, query i attending to keys j with j <= i and
// i - j < window) V for each query head h, its keys and values those of head h / (HEADS /
// KV_HEADS). Q and the output are [tokens, HEADS * HEAD_DIM], K and V [tokens, KV_HEADS *
// HEAD_DIM], all FP16, and each buffer holds whole tiles: rows up to a multiple of kKeyTile, those
// past the tokens zero in K and V.
//
// One threadgroup of four SIMD groups per (kQueryRows queries, head); each SIMD group owns a
// quarter of the head's features. For each tile of kKeyTile keys, every SIMD group multiplies its
// quarter of Q by its quarter of K^T in 8x8 fragments, the four partial scores meet in threadgroup
// memory, and each SIMD group runs the same FP32 online softmax on their sum and multiplies the
// probabilities by its quarter of V into FP32 accumulators. A lane holds two adjacent columns of
// one row of each fragment, row (qid & 4) + (lane / 2) % 4 and columns (qid & 2) * 2 + (lane % 2)
// * 2 onward, qid being lane / 4: the layout MLX's STEEL kernels read (attention.metal), which also
// puts the probabilities where the second product's first operand needs them.
[[kernel]] void gemma_attention(const device half* queries [[buffer(kQueries)]],
                                const device half* keys [[buffer(kKeys)]],
                                const device half* values [[buffer(kValues)]],
                                device half* output [[buffer(kOutput)]],
                                const constant AttentionParams& p [[buffer(kParams)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kMaxFragments = 512u / kSimdGroups / 8u;
    const uint quarter = HEAD_DIM / kSimdGroups;
    const uint fragments = quarter / 8u;
    const uint q_stride = HEADS * HEAD_DIM;
    const uint kv_stride = KV_HEADS * HEAD_DIM;
    const uint q0 = group.x * kQueryRows;
    const uint head = group.y;
    const uint kv_head = head / (HEADS / KV_HEADS);
    const ushort qid = lane / 4u;
    const uint fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint query = q0 + fm;

    const device half* q = queries + ulong(query) * q_stride + head * HEAD_DIM + sg * quarter;
    const device half* k = keys + kv_head * HEAD_DIM + sg * quarter;
    const device half* v = values + kv_head * HEAD_DIM + sg * quarter;

    float2 qf[kMaxFragments];
    float2 of[kMaxFragments];
    for (uint c = 0u; c < fragments; ++c) {
        qf[c] = float2(float(q[c * 8u + fn]), float(q[c * 8u + fn + 1u]));
        of[c] = float2(0.0f);
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    threadgroup float partials[2][kSimdGroups][kQueryRows][kKeyTile];
    const uint end = min(q0 + kQueryRows, p.tokens);
    const uint first = q0 + 1u > p.window ? (q0 + 1u - p.window) / kKeyTile * kKeyTile : 0u;
    uint buffer = 0u;
    for (uint k0 = first; k0 < end; k0 += kKeyTile, buffer ^= 1u) {
        // This SIMD group's quarter of the scores: S += Q[:, c] K[keys, c]^T.
        float2 s[kKeyTile / 8u];
        for (uint j = 0u; j < kKeyTile / 8u; ++j) {
            s[j] = float2(0.0f);
        }
        for (uint c = 0u; c < fragments; ++c) {
            for (uint j = 0u; j < kKeyTile / 8u; ++j) {
                const device half* key = k + ulong(k0 + 8u * j + fn) * kv_stride + c * 8u + fm;
                const float2 b = float2(float(key[0]), float(key[kv_stride]));
                s[j] = multiply_add(qf[c], b, s[j]);
            }
        }
        for (uint j = 0u; j < kKeyTile / 8u; ++j) {
            partials[buffer][sg][fm][8u * j + fn] = s[j].x;
            partials[buffer][sg][fm][8u * j + fn + 1u] = s[j].y;
        }
        // One barrier a tile: the next tile writes the other buffer, and the one after can
        // overwrite this one only once every SIMD group has passed the next tile's barrier.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile_max = -INFINITY;
        for (uint j = 0u; j < kKeyTile / 8u; ++j) {
            for (uint e = 0u; e < 2u; ++e) {
                const uint column = 8u * j + fn + e;
                const uint key = k0 + column;
                float score = 0.0f;
                for (uint g = 0u; g < kSimdGroups; ++g) {
                    score += partials[buffer][g][fm][column];
                }
                const bool seen = key <= query && key < p.tokens && query - key < p.window;
                s[j][e] = seen ? score * p.scale : -INFINITY;
                tile_max = max(tile_max, s[j][e]);
            }
        }
        const float new_max = max(running_max, row_max(tile_max));
        float correction = 1.0f;
        float tile_sum = 0.0f;
        if (new_max == -INFINITY) {
            for (uint j = 0u; j < kKeyTile / 8u; ++j) {
                s[j] = float2(0.0f);
            }
        } else {
            correction = precise::exp(running_max - new_max);
            for (uint j = 0u; j < kKeyTile / 8u; ++j) {
                s[j] = float2(precise::exp(s[j].x - new_max), precise::exp(s[j].y - new_max));
                tile_sum += s[j].x + s[j].y;
            }
        }
        running_sum = running_sum * correction + row_total(tile_sum);
        running_max = new_max;

        // O = O * correction + P V[keys, c].
        for (uint c = 0u; c < fragments; ++c) {
            float2 o = of[c] * correction;
            for (uint j = 0u; j < kKeyTile / 8u; ++j) {
                const device half* value = v + ulong(k0 + 8u * j + fm) * kv_stride + c * 8u + fn;
                o = multiply_add(s[j], float2(float(value[0]), float(value[1])), o);
            }
            of[c] = o;
        }
    }

    if (query < p.tokens) {
        device half* out = output + ulong(query) * q_stride + head * HEAD_DIM + sg * quarter;
        const float inverse = 1.0f / running_sum;
        for (uint c = 0u; c < fragments; ++c) {
            out[c * 8u + fn] = half(of[c].x * inverse);
            out[c * 8u + fn + 1u] = half(of[c].y * inverse);
        }
    }
}
