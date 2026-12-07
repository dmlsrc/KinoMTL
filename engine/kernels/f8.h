// F8 weights as kernels read them, one byte each, for Metal sources only: E4M3FN (exponent bias 7,
// no infinities, the all-ones patterns NaN, 448 the largest) and E5M2 (an FP16 value's top byte),
// each with its weight's scale.
#pragma once

#include <metal_stdlib>

struct f8_e4m3 {
    uchar bits;
};
struct f8_e5m2 {
    uchar bits;
};

// The byte's value in FP32, exactly: every value of these formats is one in FP32.
inline float decoded(f8_e4m3 value) {
    const uint exponent = (value.bits >> 3) & 0xFu;
    const uint mantissa = value.bits & 0x7u;
    // A subnormal is its mantissa times 2^-9; a normal value moves its exponent from bias 7 to
    // FP32's 127 and its 3 mantissa bits to the top of FP32's 23.
    uint magnitude = exponent == 0u ? as_type<uint>(float(mantissa) * 0.001953125f)
                                    : ((exponent + 120u) << 23) | (mantissa << 20);
    if (exponent == 15u && mantissa == 7u) {
        magnitude = 0x7FC00000u;
    }
    return as_type<float>(magnitude | (uint(value.bits & 0x80u) << 24));
}
inline float decoded(f8_e5m2 value) {
    return float(as_type<half>(ushort(ushort(value.bits) << 8)));
}

// An F8 weight's value as an F16 weight holds it: the
// byte decoded exactly, times the weight's scale in FP32, rounded once to F16. Read into FP32 by
// a kernel that keeps or fuses F32 weights, it is that F16 value. The family must build without
// fast math, so the product and its rounding are IEEE's, F16's subnormals included.
template <typename F8>
inline float scaled_f16(F8 value, float scale) {
    return float(half(decoded(value) * scale));
}
