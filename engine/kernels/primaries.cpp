#include "engine/kernels/primaries.hpp"

#include <array>
#include <cstddef>

namespace kinomtl::kernels {

namespace {

using Vector3 = std::array<double, 3>;

// CIE 1931 chromaticities: red, green, blue, then white.
struct Chromaticities {
    std::array<std::array<double, 2>, 3> primaries;
    std::array<double, 2> white;
};

constexpr std::array<double, 2> kD65 = {0.3127, 0.3290};

Chromaticities chromaticities(Primaries primaries) {
    switch (primaries) {
        case Primaries::rec709:
            return {{{{0.64, 0.33}, {0.30, 0.60}, {0.15, 0.06}}}, kD65};
        case Primaries::acescg:
            return {{{{0.713, 0.293}, {0.165, 0.830}, {0.128, 0.044}}}, {0.32168, 0.33767}};
        case Primaries::bt2020:
            return {{{{0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}}}, kD65};
    }
    return {};
}

// The CIE XYZ of chromaticity (x, y) at Y = 1.
Vector3 xyz(const std::array<double, 2>& xy) {
    return {xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]};
}

double at(const Matrix3& m, std::size_t row, std::size_t column) { return m[row * 3 + column]; }

Matrix3 product(const Matrix3& a, const Matrix3& b) {
    Matrix3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (std::size_t k = 0; k < 3; ++k) {
                sum += at(a, row, k) * at(b, k, column);
            }
            result[row * 3 + column] = sum;
        }
    }
    return result;
}

Vector3 applied(const Matrix3& m, const Vector3& v) {
    Vector3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        result[row] = at(m, row, 0) * v[0] + at(m, row, 1) * v[1] + at(m, row, 2) * v[2];
    }
    return result;
}

// The inverse, by cofactors over the determinant.
Matrix3 inverse(const Matrix3& m) {
    const Matrix3 cofactors = {
        at(m, 1, 1) * at(m, 2, 2) - at(m, 1, 2) * at(m, 2, 1),
        at(m, 0, 2) * at(m, 2, 1) - at(m, 0, 1) * at(m, 2, 2),
        at(m, 0, 1) * at(m, 1, 2) - at(m, 0, 2) * at(m, 1, 1),
        at(m, 1, 2) * at(m, 2, 0) - at(m, 1, 0) * at(m, 2, 2),
        at(m, 0, 0) * at(m, 2, 2) - at(m, 0, 2) * at(m, 2, 0),
        at(m, 0, 2) * at(m, 1, 0) - at(m, 0, 0) * at(m, 1, 2),
        at(m, 1, 0) * at(m, 2, 1) - at(m, 1, 1) * at(m, 2, 0),
        at(m, 0, 1) * at(m, 2, 0) - at(m, 0, 0) * at(m, 2, 1),
        at(m, 0, 0) * at(m, 1, 1) - at(m, 0, 1) * at(m, 1, 0),
    };
    const double determinant =
        at(m, 0, 0) * cofactors[0] + at(m, 0, 1) * cofactors[3] + at(m, 0, 2) * cofactors[6];
    Matrix3 result{};
    for (std::size_t index = 0; index < 9; ++index) {
        result[index] = cofactors[index] / determinant;
    }
    return result;
}

Matrix3 diagonal(const Vector3& v) { return {v[0], 0.0, 0.0, 0.0, v[1], 0.0, 0.0, 0.0, v[2]}; }

// RGB to XYZ (RP 177): the primaries' XYZ as columns, each scaled so that RGB (1, 1, 1) is the
// white point's XYZ.
Matrix3 rgb_to_xyz(const Chromaticities& c) {
    const Vector3 r = xyz(c.primaries[0]);
    const Vector3 g = xyz(c.primaries[1]);
    const Vector3 b = xyz(c.primaries[2]);
    const Matrix3 columns = {r[0], g[0], b[0], r[1], g[1], b[1], r[2], g[2], b[2]};
    return product(columns, diagonal(applied(inverse(columns), xyz(c.white))));
}

// Bradford's adaptation of XYZ from white `from` to white `to`: the cone responses scaled by the
// whites' ratios.
Matrix3 bradford(const std::array<double, 2>& from, const std::array<double, 2>& to) {
    constexpr Matrix3 kCones = {0.8951, 0.2664, -0.1614, -0.7502, 1.7135,
                                0.0367, 0.0389, -0.0685, 1.0296};
    const Vector3 source = applied(kCones, xyz(from));
    const Vector3 target = applied(kCones, xyz(to));
    const Matrix3 scale =
        diagonal({target[0] / source[0], target[1] / source[1], target[2] / source[2]});
    return product(inverse(kCones), product(scale, kCones));
}

}  // namespace

Matrix3 primaries_matrix(Primaries from, Primaries to) {
    if (from == to) {
        return {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    }
    const Chromaticities source = chromaticities(from);
    const Chromaticities target = chromaticities(to);
    Matrix3 to_xyz = rgb_to_xyz(source);
    if (source.white != target.white) {
        to_xyz = product(bradford(source.white, target.white), to_xyz);
    }
    return product(inverse(rgb_to_xyz(target)), to_xyz);
}

}  // namespace kinomtl::kernels
