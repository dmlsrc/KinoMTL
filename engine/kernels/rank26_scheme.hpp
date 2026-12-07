// The rank-26 scheme's host side, which the feed-forward and the projection share; rank26_scheme.h
// holds the scheme's tables. Its 26 block products run as one grouped product, and its form and
// combine kernels each dispatch 4-element vectors across and rows down.
#pragma once

#include <cstdint>
#include <string>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"

namespace kinomtl::kernels {

// The scheme's 26 block products as one grouped product, F16 by F16 into F32. Product p
// multiplies the rows x depth left form at `a` plus p * rows * depth elements by the depth x
// columns weight form at `b` plus p * depth * columns, stored columns x depth when `transposed_b`,
// into the rows x columns block at `c` plus p * rows * columns. Throws kinomtl::Error for an
// offset past the kernel's counts.
void encode_rank26_products(const ProductKernels& kernels, runtime::CommandBuffer& commands,
                            std::uint64_t a, std::uint64_t b, std::uint64_t c, std::int64_t rows,
                            std::int64_t depth, std::int64_t columns, bool transposed_b);
// The pipeline encode_rank26_products runs for those widths and layout, which compile in, built
// if no call has needed it yet; from any thread.
const runtime::Pipeline& rank26_products_pipeline(const ProductKernels& kernels, std::int64_t depth,
                                                  std::int64_t columns, bool transposed_b);

// Threadgroups of `threads` covering `vectors` 4-element vectors across and `rows` down.
runtime::Size3 rank26_groups(std::int64_t vectors, std::int64_t rows, std::uint32_t threads,
                             const std::string& what);

}  // namespace kinomtl::kernels
