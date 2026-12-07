#include "engine/kernels/rms_norm.hpp"

#include <limits>
#include <span>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/rms_norm.h"
#include "engine/kernels/rows.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

constexpr char kFunction[] = "rms_norm_weighted_fp32_opmath_half";
constexpr char kRowsFunction[] = "rms_norm_weighted_rows_half";

// The launch rule: one thread per kReadsPerThread elements of a row, rounded up to whole 32-thread
// simdgroups, at least one simdgroup and at most kMaxThreadgroupSize threads.
std::uint32_t threads_for(int feature_dim) {
    return row_threads(feature_dim, rms_norm::kReadsPerThread, rms_norm::kMaxThreadgroupSize)
        .threads;
}

constexpr Require require("rms_norm: ");

}  // namespace

RmsNormWeighted::RmsNormWeighted(runtime::Gpu& gpu, int feature_dim)
    : feature_dim_(feature_dim), threadgroup_size_(0) {
    require(feature_dim > 0,
            "the feature width must be positive, not " + std::to_string(feature_dim));
    threadgroup_size_ = threads_for(feature_dim);
    const runtime::Library& library = gpu.library("rms_norm");
    const runtime::FunctionConstant constants[] = {
        {rms_norm::kFeatureDimConstant, static_cast<std::uint32_t>(feature_dim)},
    };
    pipeline_ = library.pipeline(kFunction, constants, threadgroup_size_);
    const int vectors = feature_dim / 4;
    if (feature_dim % 4 == 0 && vectors <= 32 * rms_norm::kMaxVectors) {
        const runtime::FunctionConstant rows_constants[] = {
            {rms_norm::kFeatureDimConstant, static_cast<std::uint32_t>(feature_dim)},
            {rms_norm::kVectorsConstant, static_cast<std::uint32_t>((vectors + 31) / 32)},
        };
        rows_pipeline_ = library.pipeline(kRowsFunction, rows_constants, 32u * rms_norm::kSimdRows);
    }
}

void RmsNormWeighted::encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                             const runtime::TensorView& weight, const runtime::TensorView& output,
                             float eps, float weight_offset) const {
    using runtime::DType;
    const std::string width = std::to_string(feature_dim_);
    require(
        input.dtype == DType::f16 && input.rank >= 1 && input.is_dense() &&
            input.dim(-1) == feature_dim_,
        "the input must be dense F16 with a last axis of " + width + ", not " + input.describe());
    require(weight.dtype == DType::f16 && weight.rank == 1 && weight.is_dense() &&
                weight.dim(0) == feature_dim_,
            "the weight must be dense F16 [" + width + "], not " + weight.describe());
    require(output.dtype == DType::f16 && output.is_dense() && output.same_shape(input),
            "the output must be dense F16 " + input.describe() + ", not " + output.describe());
    require(input.address % alignof(_Float16) == 0 && weight.address % alignof(_Float16) == 0 &&
                output.address % alignof(_Float16) == 0,
            "input, weight and output addresses must be aligned for F16");

    const std::int64_t rows = input.numel() / feature_dim_;
    // The kernel indexes elements with 32-bit unsigned arithmetic.
    require(input.numel() <= std::int64_t{std::numeric_limits<std::uint32_t>::max()},
            input.describe() + " has more elements than the kernel's 32-bit indexing reaches");

    commands.barrier();
    commands.bind(rms_norm::kInputSlot, input.address);
    commands.bind(rms_norm::kWeightSlot, weight.address);
    commands.bind_constant(rms_norm::kEpsSlot, eps);
    commands.bind_constant(rms_norm::kWeightOffsetSlot, weight_offset);
    commands.bind(rms_norm::kOutputSlot, output.address);
    if (rows_pipeline_.valid() && input.address % 8 == 0 && weight.address % 8 == 0 &&
        output.address % 8 == 0) {
        const auto count = static_cast<std::uint32_t>(rows);
        commands.bind_constant(rms_norm::kRowsSlot, count);
        commands.dispatch(rows_pipeline_, {groups(rows, rms_norm::kSimdRows), 1, 1},
                          {32u * rms_norm::kSimdRows, 1, 1});
        return;
    }
    commands.dispatch(pipeline_, {static_cast<std::uint32_t>(rows), 1, 1},
                      {threadgroup_size_, 1, 1});
}

}  // namespace kinomtl::kernels
