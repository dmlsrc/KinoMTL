// The product kernels' operand tiles on MPP matmul2d, which product.metal and the kernels that run
// their own products of a linear layer's prepared weight (kernels::LinearWeights) share: a
// 32-column tile of a weight in either of its layouts, as matmul2d's right operand. MSL only.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#include <metal_tensor>

namespace kinomtl {
namespace kernels {
namespace product {

// A tap's B tile for output columns [col, col + 32): from [K][N], extents (N, K), or from a
// transposed [N][K], extents (K, N), which matmul2d reads as its transposed right operand.
template <bool kTrans, typename BTensor>
inline auto product_b_tile(thread BTensor& b, int col) {
    if constexpr (kTrans) {
        return b.template slice<metal::dynamic_extent, 32>(0, col);
    } else {
        return b.template slice<32, metal::dynamic_extent>(col, 0);
    }
}

// The same tile with dynamic extents, for an edge tile whose other operands have them.
template <bool kTrans, typename BTensor>
inline auto product_b_edge(thread BTensor& b, int col) {
    if constexpr (kTrans) {
        return b.slice(0, col);
    } else {
        return b.slice(col, 0);
    }
}

}  // namespace product
}  // namespace kernels
}  // namespace kinomtl
#endif
