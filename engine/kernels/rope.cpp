#include "engine/kernels/rope.hpp"

#include <limits>
#include <span>
#include <string>

#include "engine/kernels/rope.h"
#include "engine/kernels/rows.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace r = rope;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("rope: ");

}  // namespace

RmsNormRope::RmsNormRope(runtime::Gpu& gpu, int heads, int head_dim, int axes)
    : heads_(heads), head_dim_(head_dim), axes_(axes) {
    const std::int64_t width = std::int64_t{heads} * head_dim;
    require(heads > 0 && head_dim > 0 && head_dim % 8 == 0 && axes >= 0 &&
                width <= r::kMaxPairVectors * 8 * r::kMaxThreadgroupSize,
            "rows must be positive heads of a positive multiple of 8, up to " +
                std::to_string(r::kMaxPairVectors * 8 * r::kMaxThreadgroupSize) +
                " features, over axes or none, not " + std::to_string(heads) + " heads of " +
                std::to_string(head_dim) + " over " + std::to_string(axes));
    // About two pair vectors a thread (rows.hpp).
    const RowThreads rows = row_threads(width / 8, 2, r::kMaxThreadgroupSize);
    threadgroup_size_ = rows.threads;
    const runtime::FunctionConstant constants[] = {
        {r::kFeatureDimConstant, static_cast<std::uint32_t>(width)},
        {r::kHalfConstant, static_cast<std::uint32_t>(head_dim / 2)},
        {r::kAxesConstant, static_cast<std::uint32_t>(axes)},
        {r::kPairVectorsConstant, rows.held},
    };
    pipeline_ = gpu.library("rope").pipeline("rms_norm_rope", constants, threadgroup_size_);
}

void RmsNormRope::encode(runtime::CommandBuffer& commands, const TensorView& input,
                         const TensorView& weight, const TensorView& output,
                         const RopeAngles& angles, float eps) const {
    const std::int64_t width = std::int64_t{heads_} * head_dim_;
    const std::string rows_text = "dense, 8-byte aligned F16 [rows, " + std::to_string(width) + "]";
    require_rows(require, input, width, DType::f16, "the input");
    require(output.dtype == DType::f16 && output.rank == 2 && output.is_dense() &&
                output.dim(1) == width && output.dim(0) == input.dim(0) && output.address % 8 == 0,
            "the output must be the input's shape, " + rows_text + ", not " + output.describe());
    require(weight.dtype == DType::f16 && weight.rank == 1 && weight.is_dense() &&
                weight.dim(0) == width && weight.address % 8 == 0,
            "the weight must be dense, 8-byte aligned F16 [" + std::to_string(width) + "], not " +
                weight.describe());
    const bool rotate = axes_ != 0;
    require(!rotate || angles.axes == axes_, "the angles have " + std::to_string(angles.axes) +
                                                 " position axes, the pipeline " +
                                                 std::to_string(axes_));
    require(!rotate || (angles.padding >= 0 && angles.padding <= width / 2),
            "the unrotated pairs, " + std::to_string(angles.padding) + ", exceed the row's " +
                std::to_string(width / 2));
    require(!rotate || (angles.positions != 0 && angles.positions % 4 == 0 && angles.grid != 0 &&
                        angles.grid % 4 == 0),
            "the positions and the grid must be 4-byte aligned GPU addresses");
    const std::int64_t stride = !rotate                       ? 0
                                : angles.position_stride == 0 ? axes_
                                                              : angles.position_stride;
    require(stride >= axes_, "the positions' stride, " + std::to_string(stride) +
                                 ", is less than the axes, " + std::to_string(axes_));
    require(eps > 0.0f, "the RMSNorm's eps must be positive");
    require(input.dim(0) <= std::int64_t{std::numeric_limits<std::uint32_t>::max()} &&
                stride <= std::int64_t{std::numeric_limits<std::uint32_t>::max()},
            "the rows or the positions' stride exceed 32 bits");
    const r::Params params{static_cast<std::uint32_t>(input.dim(0)),
                           static_cast<std::uint32_t>(rotate ? angles.padding : 0),
                           static_cast<std::uint32_t>(stride), eps};
    if (params.rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(r::kInput, input.address);
    commands.bind(r::kOutput, output.address);
    commands.bind(r::kWeight, weight.address);
    if (rotate) {
        commands.bind(r::kPositions, angles.positions);
        commands.bind(r::kGrid, angles.grid);
    }
    commands.bind_constant(r::kParams, params);
    commands.dispatch(pipeline_, {params.rows, 1, 1}, {threadgroup_size_, 1, 1});
}

}  // namespace kinomtl::kernels
