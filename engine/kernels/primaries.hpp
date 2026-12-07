// Linear RGB primaries and the 3x3 matrices between them, in double, for the kernels that convert
// HDR light (hdr.hpp).
#pragma once

#include <array>

namespace kinomtl::kernels {

// Linear-light RGB primaries, each with its white point.
enum class Primaries {
    rec709,  // ITU-R BT.709, sRGB's: white D65
    acescg,  // ACES AP1, ACEScg's: the ACES white point (x 0.32168, y 0.33767)
    bt2020,  // ITU-R BT.2020, which BT.2100 keeps: white D65
};

// A 3x3 matrix, row-major.
using Matrix3 = std::array<double, 9>;

// The matrix that takes linear light in `from` primaries to `to`'s: each set's RGB to CIE XYZ from
// its chromaticities (SMPTE RP 177), a Bradford adaptation between the white points where they
// differ, and XYZ to `to`'s RGB, as colour-science's matrix_RGB_to_RGB with Bradford (which
// upstream LTX uses) and OpenColorIO's build_conversion_matrix compute it. Every row sums to 1,
// white to white.
Matrix3 primaries_matrix(Primaries from, Primaries to);

}  // namespace kinomtl::kernels
