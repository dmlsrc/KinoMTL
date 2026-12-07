// rms_norm_weighted_fp32_opmath: weighted RMSNorm over the last axis, one threadgroup per
// row. The sum of squares, the reciprocal root and the scale run in FP32 registers, with one
// rounding to the storage type on store; weight_offset keeps Gemma 3's 1 + w in FP32.
//
// The signature is the one mx.fast.metal_kernel generates for this body, written out, except that
// FEATURE_DIM is a function constant set when the pipeline is built rather than a template
// argument. Safe math.
#include <metal_stdlib>

#include "engine/kernels/rms_norm.h"

using namespace metal;
using namespace kinomtl::kernels::rms_norm;

// uint: every comparison and product in the body converts it to uint, so this is the same
// arithmetic as an int, without sign-compare warnings.
constant uint FEATURE_DIM [[function_constant(kFeatureDimConstant)]];
constant constexpr int READS_PER_THREAD = kReadsPerThread;

template <typename T>
[[kernel]] void rms_norm_weighted_fp32_opmath(
    const device T* inp [[buffer(kInputSlot)]], const device T* weight [[buffer(kWeightSlot)]],
    const constant float& eps [[buffer(kEpsSlot)]],
    const constant float& weight_offset [[buffer(kWeightOffsetSlot)]],
    device T* out [[buffer(kOutputSlot)]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]) {
    uint row = threadgroup_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_group = simdgroup_index_in_threadgroup;
    uint simd_groups = (threads_per_threadgroup.x + 31u) / 32u;

    threadgroup float local_sums[32];
    threadgroup float inverse_rms;
    // In 64 bits: an input past 2^32 elements would wrap a 32-bit offset onto earlier rows.
    const ulong row_offset = ulong(row) * FEATURE_DIM;

    float sum_squares = 0.0f;
    for (uint base = lid * READS_PER_THREAD; base < FEATURE_DIM;
         base += threads_per_threadgroup.x * READS_PER_THREAD) {
        for (uint read = 0u; read < READS_PER_THREAD; ++read) {
            uint channel = base + read;
            if (channel < FEATURE_DIM) {
                float x = float(inp[row_offset + channel]);
                sum_squares = metal::fma(x, x, sum_squares);
            }
        }
    }

    sum_squares = simd_sum(sum_squares);
    if (simd_lane == 0u) {
        local_sums[simd_group] = sum_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0u) {
        float partial = simd_lane < simd_groups ? local_sums[simd_lane] : 0.0f;
        partial = simd_sum(partial);
        if (simd_lane == 0u) {
            inverse_rms = metal::precise::rsqrt(partial / float(FEATURE_DIM) + float(eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = lid * READS_PER_THREAD; base < FEATURE_DIM;
         base += threads_per_threadgroup.x * READS_PER_THREAD) {
        for (uint read = 0u; read < READS_PER_THREAD; ++read) {
            uint channel = base + read;
            if (channel < FEATURE_DIM) {
                float result = float(inp[row_offset + channel]) * inverse_rms;
                result *= float(weight[channel]) + float(weight_offset);
                out[row_offset + channel] = T(result);
            }
        }
    }
}

// FP16 storage, the policy for every KinoMTL activation.
template [[host_name("rms_norm_weighted_fp32_opmath_half")]] [[kernel]]
decltype(rms_norm_weighted_fp32_opmath<half>) rms_norm_weighted_fp32_opmath<half>;

constant uint VECTORS [[function_constant(kVectorsConstant)]];

// The same norm with each row in one simdgroup's registers, kSimdRows rows a threadgroup: lane l
// holds the row's 4-element vectors l, l + 32, ..., so the row is read once and sums with
// simd_sum alone, with no barrier. The same FP32 arithmetic and one rounding; the sum of squares
// runs in another order. For rows of whole 4-element vectors, up to 1,024 features, 8-byte
// aligned.
[[kernel]] void rms_norm_weighted_rows_half(const device half4* inp [[buffer(kInputSlot)]],
                                            const device half4* weight [[buffer(kWeightSlot)]],
                                            const constant float& eps [[buffer(kEpsSlot)]],
                                            const constant float& weight_offset
                                            [[buffer(kWeightOffsetSlot)]],
                                            device half4* out [[buffer(kOutputSlot)]],
                                            const constant uint& rows [[buffer(kRowsSlot)]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint simd_group [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * uint(kSimdRows) + simd_group;
    if (row >= rows) {
        return;
    }
    const uint vectors = FEATURE_DIM / 4u;
    // In 64 bits: an input past 2^32 elements would wrap a 32-bit offset onto earlier rows.
    const ulong row_offset = ulong(row) * vectors;
    float4 values[kMaxVectors];
    float sum_squares = 0.0f;
    for (uint v = 0u; v < VECTORS; ++v) {
        const uint index = lane + 32u * v;
        values[v] = index < vectors ? float4(inp[row_offset + index]) : float4(0.0f);
        sum_squares = metal::fma(values[v].x, values[v].x, sum_squares);
        sum_squares = metal::fma(values[v].y, values[v].y, sum_squares);
        sum_squares = metal::fma(values[v].z, values[v].z, sum_squares);
        sum_squares = metal::fma(values[v].w, values[v].w, sum_squares);
    }
    const float inverse_rms =
        metal::precise::rsqrt(simd_sum(sum_squares) / float(FEATURE_DIM) + float(eps));
    for (uint v = 0u; v < VECTORS; ++v) {
        const uint index = lane + 32u * v;
        if (index < vectors) {
            float4 result = values[v] * inverse_rms;
            result *= float4(weight[index]) + float(weight_offset);
            out[row_offset + index] = half4(result);
        }
    }
}
