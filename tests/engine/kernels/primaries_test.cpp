// The primaries matrices (kernels/primaries.hpp) against published values: OpenColorIO's own
// expectations for ACES AP1 to linear Rec.709 with Bradford's adaptation (its BuiltinTransform
// test, to the 8 decimals it prints) and for Rec.709 to BT.2020 (its ColorSpace test's
// scene-linear Rec.2020, to 11 decimals), and ACEScg to BT.2020 as colour-science computes it with
// Bradford (to 8 decimals). Every matrix carries white to white, its rows summing
// to 1; each pair's two directions are inverses; the same primaries give the identity.
#include "engine/kernels/primaries.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <print>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using kernels::Matrix3;
using kernels::Primaries;
using kernels::primaries_matrix;

constexpr std::array<Primaries, 3> kAll = {Primaries::rec709, Primaries::acescg, Primaries::bt2020};

double worst_difference(const Matrix3& a, const Matrix3& b) {
    double worst = 0.0;
    for (std::size_t index = 0; index < a.size(); ++index) {
        worst = std::max(worst, std::fabs(a[index] - b[index]));
    }
    return worst;
}

Matrix3 product(const Matrix3& a, const Matrix3& b) {
    Matrix3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            for (std::size_t k = 0; k < 3; ++k) {
                result[row * 3 + column] += a[row * 3 + k] * b[k * 3 + column];
            }
        }
    }
    return result;
}

constexpr Matrix3 kIdentity = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

void check_published() {
    // OpenColorIO, tests/cpu/transforms/BuiltinTransform_tests.cpp.
    constexpr Matrix3 kAp1ToRec709 = {1.70505099,  -0.62179212, -0.08325887,
                                      -0.13025642, 1.14080474,  -0.01054832,
                                      -0.02400336, -0.12896898, 1.15297233};
    // OpenColorIO, tests/cpu/ColorSpace_tests.cpp: scene-linear Rec.2020 from scene-linear
    // Rec.709.
    constexpr Matrix3 kRec709ToBt2020 = {0.627403895935, 0.329283038378, 0.043313065687,
                                         0.069097289358, 0.919540395075, 0.011362315566,
                                         0.016391438875, 0.088013307877, 0.895595253248};
    // colour-science's matrix_RGB_to_RGB with Bradford, to 8 decimals.
    constexpr Matrix3 kAcescgToBt2020 = {1.02582475,  -0.02005319, -0.00577156,
                                         -0.00223437, 1.00458650,  -0.00235213,
                                         -0.00501335, -0.02529007, 1.03030342};
    const double ap1 =
        worst_difference(primaries_matrix(Primaries::acescg, Primaries::rec709), kAp1ToRec709);
    const double bt2020 =
        worst_difference(primaries_matrix(Primaries::rec709, Primaries::bt2020), kRec709ToBt2020);
    const double acescg =
        worst_difference(primaries_matrix(Primaries::acescg, Primaries::bt2020), kAcescgToBt2020);
    std::print(
        "AP1 to Rec.709 within {:.1e}, Rec.709 to BT.2020 within {:.1e}, ACEScg to "
        "BT.2020 within {:.1e}\n",
        ap1, bt2020, acescg);
    KINOMTL_EXPECT(ap1 <= 5e-9, "AP1 to Rec.709 is OpenColorIO's to 8 decimals");
    KINOMTL_EXPECT(bt2020 <= 5e-12, "Rec.709 to BT.2020 is OpenColorIO's to 11 decimals");
    KINOMTL_EXPECT(acescg <= 5e-9, "ACEScg to BT.2020 is colour-science's to 8 decimals");
}

void check_structure() {
    for (const Primaries from : kAll) {
        for (const Primaries to : kAll) {
            const Matrix3 m = primaries_matrix(from, to);
            double row_error = 0.0;
            for (std::size_t row = 0; row < 3; ++row) {
                row_error = std::max(row_error,
                                     std::fabs(m[row * 3] + m[row * 3 + 1] + m[row * 3 + 2] - 1.0));
            }
            KINOMTL_EXPECT(row_error <= 1e-12, "every row sums to 1, white to white");
            const double inverse =
                worst_difference(product(m, primaries_matrix(to, from)), kIdentity);
            KINOMTL_EXPECT(inverse <= 1e-12, "the two directions are inverses");
            if (from == to) {
                KINOMTL_EXPECT(m == kIdentity, "the same primaries give the identity exactly");
            }
        }
    }
}

}  // namespace

int main() {
    return kinomtl::test::run("primaries", [] {
        check_published();
        check_structure();
    });
}
