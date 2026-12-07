// LTX's split RoPE frequency grid, which its transformer and text encoder give the RoPE kernel
// (engine/kernels/rope.hpp): for `dim` features over `axes` position axes, count = dim / (2 axes)
// values theta^(i / (count - 1)) * pi / 2 computed in double and narrowed to F32 (pi / 2 alone when
// count is 1), and the pairs that stay unrotated, dim / 2 - count * axes.
#pragma once

#include <vector>

namespace kinomtl::ltx2 {

struct RopeGrid {
    std::vector<float> frequencies;
    int padding = 0;
};

// Throws kinomtl::Error without axes, for an odd or empty width, or for a width too small for its
// axes.
RopeGrid split_rope_grid(int dim, int axes, double theta);

}  // namespace kinomtl::ltx2
