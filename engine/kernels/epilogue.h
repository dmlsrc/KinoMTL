// The element-wise functions kernels apply in their epilogues, in FP32: tanh GELU, SiLU with the
// precise exponential, and a clip to [-1, 1] that passes a value that is not finite. MSL only.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>

namespace kinomtl {
namespace kernels {

// Tanh GELU: the fast tanh of an argument clamped to [-10, 10], where tanh has already saturated in
// low precision. T is float or a float vector.
template <typename T>
inline T tanh_gelu(T x) {
    const T x3 = x * x * x;
    const T inner = 0.7978845608028654f * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + metal::fast::tanh(metal::clamp(inner, -10.0f, 10.0f)));
}

// SiLU with the precise exponential. T is float or a float vector.
template <typename T>
inline T precise_silu(T x) {
    return x / (1.0f + metal::precise::exp(-x));
}

// `x` clamped to [-1, 1]; a value that is not finite passes unchanged, for a finite check after,
// where a clamp would make an infinity a bound and a NaN -1.
inline float clip_finite(float x) { return metal::isfinite(x) ? metal::clamp(x, -1.0f, 1.0f) : x; }

}  // namespace kernels
}  // namespace kinomtl
#endif
