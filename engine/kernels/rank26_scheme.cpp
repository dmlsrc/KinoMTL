#include "engine/kernels/rank26_scheme.hpp"

#include <array>
#include <cstddef>
#include <limits>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/rank26_scheme.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace scheme = rank26_scheme;

constexpr Require require("rank-26: ");

// The block products' types, widths and layout: everything but addresses, rows and tables.
ProductCall products_call(std::int64_t depth, std::int64_t columns, bool transposed_b) {
    ProductCall call;
    call.a_dtype = runtime::DType::f16;
    call.b_dtype = runtime::DType::f16;
    call.c_dtype = runtime::DType::f32;
    call.columns = columns;
    call.depth = depth;
    call.a_row_stride = depth;
    call.c_row_stride = columns;
    call.transposed_b = transposed_b;
    call.fixed_widths = true;
    return call;
}

}  // namespace

const runtime::Pipeline& rank26_products_pipeline(const ProductKernels& kernels, std::int64_t depth,
                                                  std::int64_t columns, bool transposed_b) {
    return product_pipeline(kernels, products_call(depth, columns, transposed_b));
}

void encode_rank26_products(const ProductKernels& kernels, runtime::CommandBuffer& commands,
                            std::uint64_t a, std::uint64_t b, std::uint64_t c, std::int64_t rows,
                            std::int64_t depth, std::int64_t columns, bool transposed_b) {
    std::array<product::Group, scheme::kRank> group_table{};
    std::array<product::Tap, scheme::kRank> tap_table{};
    for (int p = 0; p < scheme::kRank; ++p) {
        const std::int64_t a_offset = p * rows * depth;
        require(a_offset <= std::numeric_limits<int>::max(), "a chunk's forms pass 31 bits");
        tap_table[static_cast<std::size_t>(p)] = {
            static_cast<int>(a_offset), u32(p * depth * columns, "a weight form's offset")};
        group_table[static_cast<std::size_t>(p)] = {
            static_cast<std::uint32_t>(p), 1, u32(p * rows * columns, "a product's offset"), 0};
    }
    ProductCall call = products_call(depth, columns, transposed_b);
    call.a = a;
    call.b = b;
    call.c = c;
    call.rows = rows;
    call.groups = group_table;
    call.taps = tap_table;
    encode_product(kernels, commands, call);
}

runtime::Size3 rank26_groups(std::int64_t vectors, std::int64_t rows, std::uint32_t threads,
                             const std::string& what) {
    return {groups(vectors, threads), u32(rows, what + " rows"), 1};
}

}  // namespace kinomtl::kernels
