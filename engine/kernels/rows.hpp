// What the row kernels share, each working through rows of features a threadgroup a row: the rows
// they read and write, dense with their 4-element vectors aligned, and how many threads a row
// takes.
#pragma once

#include <cstdint>
#include <string_view>

#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

// Refuses through `require`, naming `what`, a view that is not rows of `width` features as a row
// kernel reads them: dense `dtype` [rows, width], at an address aligned to 4-element vectors.
void require_rows(const Require& require, const runtime::TensorView& view, std::int64_t width,
                  runtime::DType dtype, std::string_view what);

// A row's threadgroup: its threads, and the items each thread holds.
struct RowThreads {
    std::uint32_t threads = 0;
    std::uint32_t held = 0;
};

// About `per_thread` of a row's `items` a thread, in whole 32-thread simdgroups, at least one and
// at most `max_threads`.
RowThreads row_threads(std::int64_t items, std::int64_t per_thread, std::uint32_t max_threads);

// The threadgroup of a kernel that reads rows of `features` as 4-element vectors, about four
// vectors a thread and at most `max_vectors`. Refuses through `require` a feature count that is
// not a positive multiple of 4 or more than the kernel holds.
RowThreads vector_row_threads(const Require& require, std::int64_t features,
                              std::int64_t max_vectors, std::uint32_t max_threads);

}  // namespace kinomtl::kernels
