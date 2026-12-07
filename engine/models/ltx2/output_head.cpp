#include "engine/models/ltx2/output_head.hpp"

#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::DType;
using runtime::TensorView;

constexpr Require require("output head: ");

// The bytes of `max_rows` rows of a shift and a scale.
std::size_t row_bytes(int width, int max_rows) {
    require(width > 0 && max_rows > 0, "the head needs a positive width and rows, not " +
                                           std::to_string(width) + " and " +
                                           std::to_string(max_rows));
    return static_cast<std::size_t>(max_rows) * 2 * static_cast<std::size_t>(width) * sizeof(float);
}

}  // namespace

OutputHead::OutputHead(runtime::Gpu& gpu, int width, int max_rows, DType hidden)
    : width_(width),
      max_rows_(max_rows),
      modulate_(gpu, width, Modulate::Norm::layer, hidden),
      table_rows_(gpu),
      rows_(gpu.new_buffer(row_bytes(width, max_rows), runtime::Storage::shared,
                           runtime::Residency::activations, "output head rows")) {}

void OutputHead::encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                        const layers::Linear& proj_out, const TensorView& table,
                        const TensorView& embedded, std::uint64_t token_rows,
                        const runtime::Signal& x, const runtime::Signal& modulated,
                        const runtime::Signal& out, float eps) const {
    require(embedded.dtype == DType::f16 && embedded.rank == 2 && embedded.is_dense() &&
                embedded.dim(1) == width_ && embedded.dim(0) > 0 && embedded.dim(0) <= max_rows_,
            "the embedded timesteps must be dense F16 [1 to " + std::to_string(max_rows_) + ", " +
                std::to_string(width_) + "], not " + embedded.describe());
    require(proj_out.in_features() == width_,
            "proj_out reads " + std::to_string(proj_out.in_features()) + " features, not the " +
                std::to_string(width_) + " of the stream");
    require(x.dtype == modulate_.input() && modulated.dtype == DType::f16 &&
                modulated.length == x.length &&
                (x.dtype == DType::f16 || modulated.address != x.address),
            "the modulated rows must be FP16 rows of x's shape, apart from x unless x is FP16, "
            "not " +
                modulated.describe() + " for " + x.describe());
    const std::int64_t rows = embedded.dim(0);
    const std::int64_t shape[3] = {rows, 1, width_};
    table_rows_.encode(
        commands, table, TensorView::dense(DType::f16, shape, embedded.address, embedded.host), 0,
        runtime::view(rows_, DType::f32, {rows, 2, width_}), ModulationTable::Rows::shared);
    const std::int64_t stride = 2 * std::int64_t{width_};
    const Modulation shift{rows_.gpu_address(), stride, token_rows};
    const Modulation scale{rows_.gpu_address() + static_cast<std::uint64_t>(width_) * 4, stride,
                           token_rows};
    modulate_.encode(commands, x.rows(), modulated.rows(), scale, shift, eps);
    proj_out.encode(kernels, commands, modulated, out);
}

}  // namespace kinomtl::ltx2
