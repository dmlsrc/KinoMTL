// Kernels over plain arrays of values (values.hpp): a zero fill, the first value that is not
// finite, rows converted through one operation, and SiLU times up. The family builds without fast
// math, so an addition rounds as IEEE 754 binary32 does and exp is the precise one.
#include <metal_stdlib>

#include "engine/kernels/values.h"

using namespace metal;
using namespace kinomtl::kernels::values;

[[kernel]] void kinomtl_values_fill_zero(device uint* out [[buffer(kFillOutput)]],
                                         constant uint& count [[buffer(kFillCount)]],
                                         uint gid [[thread_position_in_grid]]) {
    if (gid < count) {
        out[gid] = 0u;
    }
}

// An F16 or F32 value is not finite when its exponent bits are all ones.
inline bool nonfinite(ushort bits) { return (bits & 0x7C00u) == 0x7C00u; }
inline bool nonfinite(uint bits) { return (bits & 0x7F800000u) == 0x7F800000u; }

// Thread t reads values t, t + T, t + 2 T, ... of the T threads' grid, so neighbors read
// neighbors, and records the first that is not finite as 0xFFFFFFFF less its index, by an atomic
// maximum: the highest record is the lowest index.
template <typename Bits>
[[kernel]] void kinomtl_values_first_nonfinite(const device Bits* values [[buffer(kScanValues)]],
                                               device atomic_uint* result [[buffer(kScanResult)]],
                                               constant uint& count [[buffer(kScanCount)]],
                                               uint gid [[thread_position_in_grid]]) {
    const ulong threads = (ulong(count) + kScanPerThread - 1) / kScanPerThread;
    for (uint i = 0; i < kScanPerThread; ++i) {
        const ulong index = ulong(gid) + i * threads;
        if (index >= count) {
            return;
        }
        if (nonfinite(values[index])) {
            atomic_fetch_max_explicit(result, 0xFFFFFFFFu - uint(index), memory_order_relaxed);
            return;
        }
    }
}

template [[host_name("kinomtl_values_first_nonfinite_f16")]] [[kernel]]
decltype(kinomtl_values_first_nonfinite<ushort>) kinomtl_values_first_nonfinite<ushort>;
template [[host_name("kinomtl_values_first_nonfinite_f32")]] [[kernel]]
decltype(kinomtl_values_first_nonfinite<uint>) kinomtl_values_first_nonfinite<uint>;

// Output row k's value n: the source's row k, or rows[k] with `gather`, value n, through the
// operation in FP32, then rounded once to TD.
template <typename TS, typename TD>
[[kernel]] void kinomtl_values_map(const device TS* source [[buffer(kMapSource)]],
                                   const device uint* rows [[buffer(kMapRows)]],
                                   device TD* out [[buffer(kMapOutput)]],
                                   constant MapParams& p [[buffer(kMapParams)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x;
    const uint k = gid.y;
    if (n >= p.columns || k >= p.rows) {
        return;
    }
    const uint row = p.gather != 0 ? rows[k] : k;
    float value = float(source[ulong(row) * p.row_stride + n]);
    if (p.operation == kMapAdd) {
        value = value + p.addend;
    } else if (p.operation == kMapExpAdd) {
        value = exp(value) + p.addend;
    }
    out[ulong(k) * p.columns + n] = TD(value);
}

// out[r][n] = silu(g) * u for g = in[r][n] and u = in[r][hidden + n]: silu(g) in FP32 with the
// precise exponential, rounded to FP16, then times u in FP16. One thread per four units; row
// offsets in 64 bits, for a product of more than 2^32 values. SiLU takes g times the reciprocal of
// 1 + e^-g, not the quotient: with the division the pass was bound by its arithmetic, 17 to 19%
// over the time of the same pass copying g, and with the reciprocal it runs at that copy's time.
// Over every FP16 g, 2 of 63,488 finite results round 1 FP16 ulp from SiLU in FP64, against 1
// with the division.
[[kernel]] void kinomtl_values_silu_mul_f16(const device half4* gate_up [[buffer(kSiluMulInput)]],
                                            device half4* out [[buffer(kSiluMulOutput)]],
                                            constant SiluMulParams& p [[buffer(kSiluMulParams)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    const uint vector = gid.x;
    const uint row = gid.y;
    if (vector >= p.vectors || row >= p.rows) {
        return;
    }
    const ulong at = ulong(row) * (2u * ulong(p.vectors)) + vector;
    const float4 g = float4(gate_up[at]);
    const half4 activated = half4(g * (1.0f / (1.0f + precise::exp(-g))));
    out[ulong(row) * p.vectors + vector] = activated * gate_up[at + p.vectors];
}

template [[host_name("kinomtl_values_map_bf16_f16")]] [[kernel]]
decltype(kinomtl_values_map<bfloat, half>) kinomtl_values_map<bfloat, half>;
template [[host_name("kinomtl_values_map_bf16_f32")]] [[kernel]]
decltype(kinomtl_values_map<bfloat, float>) kinomtl_values_map<bfloat, float>;
template [[host_name("kinomtl_values_map_f16_f16")]] [[kernel]]
decltype(kinomtl_values_map<half, half>) kinomtl_values_map<half, half>;
template [[host_name("kinomtl_values_map_f16_f32")]] [[kernel]]
decltype(kinomtl_values_map<half, float>) kinomtl_values_map<half, float>;
template [[host_name("kinomtl_values_map_f32_f16")]] [[kernel]]
decltype(kinomtl_values_map<float, half>) kinomtl_values_map<float, half>;
template [[host_name("kinomtl_values_map_f32_f32")]] [[kernel]]
decltype(kinomtl_values_map<float, float>) kinomtl_values_map<float, float>;
