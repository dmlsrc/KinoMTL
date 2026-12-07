#include "engine/kernels/rows.hpp"

#include <algorithm>
#include <string>

namespace kinomtl::kernels {

void require_rows(const Require& require, const runtime::TensorView& view, std::int64_t width,
                  runtime::DType dtype, std::string_view what) {
    const std::uint64_t alignment = 4 * runtime::dtype_size(dtype);
    if (view.dtype != dtype || view.rank != 2 || !view.is_dense() || view.dim(1) != width ||
        view.address % alignment != 0) {
        require(false, std::string(what) + " must be dense, " + std::to_string(alignment) +
                           "-byte aligned " + std::string(runtime::dtype_name(dtype)) + " [rows, " +
                           std::to_string(width) + "], not " + view.describe());
    }
}

RowThreads row_threads(std::int64_t items, std::int64_t per_thread, std::uint32_t max_threads) {
    const std::int64_t threads = std::clamp<std::int64_t>(
        ((items + per_thread - 1) / per_thread + 31) / 32 * 32, 32, max_threads);
    return {static_cast<std::uint32_t>(threads),
            static_cast<std::uint32_t>((items + threads - 1) / threads)};
}

RowThreads vector_row_threads(const Require& require, std::int64_t features,
                              std::int64_t max_vectors, std::uint32_t max_threads) {
    const std::int64_t most = max_vectors * 4 * max_threads;
    if (features <= 0 || features % 4 != 0 || features > most) {
        require(false, "a row must be a positive multiple of 4 features up to " +
                           std::to_string(most) + ", not " + std::to_string(features));
    }
    return row_threads(features / 4, 4, max_threads);
}

}  // namespace kinomtl::kernels
