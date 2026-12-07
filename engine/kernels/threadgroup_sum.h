// The sum of a value over a threadgroup, for the kernels that reduce a row in one threadgroup:
// gemma.metal, modulation.metal and rope.metal. MSL only.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>

namespace kinomtl {
namespace kernels {

// The sum of every thread's `value` over the threadgroup, returned to every thread. Each
// simdgroup sums the partials itself, so one barrier serves; a second reduction needs partials
// of its own.
inline float threadgroup_sum(float value, threadgroup float* partials, uint simd_lane,
                             uint simd_group, uint threads) {
    value = metal::simd_sum(value);
    if (simd_lane == 0u) {
        partials[simd_group] = value;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint groups = (threads + 31u) / 32u;
    return metal::simd_sum(simd_lane < groups ? partials[simd_lane] : 0.0f);
}

}  // namespace kernels
}  // namespace kinomtl
#endif
