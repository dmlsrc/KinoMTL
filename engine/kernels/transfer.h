// HDR transfer functions, for Metal sources only, in FP32, each from its document:
//
//   ACEScct  AMPAS S-2016-001: codes to linear ACEScg light, and back
//   LogC3    ARRI's ALEXA LogC3 at EI 800: codes to linear light
//   PQ       SMPTE ST 2084, as ITU-R BT.2100 adopts it: display light to codes
//   sRGB     IEC 61966-2-1's EOTF: codes to linear light, SDR white at 1.0
//
// BT.2100's HLG is in hlg_x420.h, with the 4:2:0 packing it goes through.
// An input outside a function's domain is clipped to it, and NaN, through clamp's and max's IEEE
// maxNum, to the lower bound.
#pragma once

#include <metal_stdlib>

// ACEScct codes to linear ACEScg light: (c - 0.0729055341958355) / 10.5402377416545 up to the
// break code 0.155251141552511, and 2^(17.52 c - 9.72) above it.
inline float3 acescct_to_linear(float3 codes) {
    const float3 toe = (codes - 0.0729055341958355f) / 10.5402377416545f;
    const float3 logarithmic = metal::exp2(codes * 17.52f - 9.72f);
    return metal::select(toe, logarithmic, codes > 0.155251141552511f);
}

// Linear ACEScg light to ACEScct codes, negative light as black: 10.5402377416545 x +
// 0.0729055341958355 up to 2^-7, and (log2(x) + 9.72) / 17.52 above it, clipped to [0, 1].
inline float3 linear_to_acescct(float3 light) {
    const float3 x = metal::max(light, 0.0f);
    const float3 toe = 10.5402377416545f * x + 0.0729055341958355f;
    const float3 logarithmic = (metal::log2(x) + 9.72f) / 17.52f;
    return metal::clamp(metal::select(toe, logarithmic, x > 0.0078125f), 0.0f, 1.0f);
}

// LogC3 codes x (EI 800) to linear light: (x - f) / e below the break code e cut + f, and
// (10^((x - d) / c) - b) / a from it on, with cut 0.010591, a 5.555556, b 0.052272, c 0.247190,
// d 0.385537, e 5.367655 and f 0.092809.
inline float3 logc3_to_linear(float3 codes) {
    const float3 toe = (codes - 0.092809f) / 5.367655f;
    const float3 logarithmic =
        (metal::exp10((codes - 0.385537f) / 0.247190f) - 0.052272f) / 5.555556f;
    return metal::select(toe, logarithmic, codes >= 5.367655f * 0.010591f + 0.092809f);
}

// sRGB codes, clipped to [0, 1], to linear light: c / 12.92 up to the break code 0.04045, and
// ((c + 0.055) / 1.055)^2.4 above it.
inline float3 srgb_to_linear(float3 codes) {
    const float3 c = metal::clamp(codes, 0.0f, 1.0f);
    const float3 toe = c / 12.92f;
    const float3 power = metal::pow((c + 0.055f) / 1.055f, 2.4f);
    return metal::select(power, toe, c <= 0.04045f);
}

// Display light over 10000 cd/m2, clipped to [0, 1], to PQ codes (ST 2084's inverse EOTF):
// ((c1 + c2 Y^m1) / (1 + c3 Y^m1))^m2, with m1 2610 / 16384, m2 2523 / 32, c1 107 / 128,
// c2 2413 / 128 and c3 2392 / 128.
inline float3 pq_codes(float3 light) {
    const float3 y = metal::pow(metal::clamp(light, 0.0f, 1.0f), 0.1593017578125f);
    return metal::pow((0.8359375f + 18.8515625f * y) / (1.0f + 18.6875f * y), 78.84375f);
}
