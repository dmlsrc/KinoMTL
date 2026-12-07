#include "engine/models/ltx2/rope_grid.hpp"

#include <cmath>
#include <numbers>
#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("rope: ");

}  // namespace

RopeGrid split_rope_grid(int dim, int axes, double theta) {
    require(axes > 0 && dim > 0 && dim % 2 == 0,
            "split RoPE needs positive axes and an even width, not " + std::to_string(axes) +
                " and " + std::to_string(dim));
    const int count = dim / (2 * axes);
    require(count > 0, "a width of " + std::to_string(dim) + " is too small for " +
                           std::to_string(axes) + " position axes");
    RopeGrid grid;
    grid.frequencies.resize(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const double exponent = count == 1 ? 0.0 : static_cast<double>(i) / (count - 1);
        grid.frequencies[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(theta, exponent) * std::numbers::pi / 2);
    }
    grid.padding = dim / 2 - count * axes;
    return grid;
}

}  // namespace kinomtl::ltx2
