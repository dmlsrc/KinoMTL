#include "engine/models/ltx2/kernels/duration.hpp"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/models/ltx2/kernels/duration.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::groups;
using kernels::u32;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::TensorView;
namespace dk = duration;

constexpr Require require("duration head kernels: ");

// Whether `view` is a dense F32 view on the GPU of `shape`, 4-byte aligned.
bool is(const TensorView& view, std::initializer_list<std::int64_t> shape) {
    if (view.dtype != DType::f32 || !view.is_dense() || view.address == 0 ||
        view.address % 4 != 0 || view.rank != static_cast<int>(shape.size())) {
        return false;
    }
    int axis = 0;
    for (const std::int64_t extent : shape) {
        if (view.dim(axis++) != extent) {
            return false;
        }
    }
    return true;
}

std::string f32(std::initializer_list<std::int64_t> shape) {
    std::string text = "F32 [";
    for (const std::int64_t extent : shape) {
        text += (text.back() == '[' ? "" : ", ") + std::to_string(extent);
    }
    return text + "]";
}

void check(const TensorView& view, std::initializer_list<std::int64_t> shape, const char* what) {
    require(is(view, shape), std::string(what) + " must be dense " + f32(shape) +
                                 " on the GPU, not " + view.describe());
}

}  // namespace

DurationKernels::DurationKernels(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("ltx2_duration");
    add_rows = library.pipeline("kinomtl_duration_add_rows");
    pool = library.pipeline("kinomtl_duration_pool");
    tail = library.pipeline("kinomtl_duration_tail");
}

void encode_add_rows(const DurationKernels& kernels, CommandBuffer& commands,
                     const TensorView& matrix, const TensorView& vector, std::int64_t first,
                     std::int64_t rows) {
    require(matrix.rank == 2, "the matrix must be [rows, width], not " + matrix.describe());
    const std::int64_t width = matrix.dim(1);
    check(matrix, {matrix.dim(0), width}, "the matrix");
    check(vector, {width}, "the vector");
    require(first >= 0 && rows >= 1 && first + rows <= matrix.dim(0),
            "rows " + std::to_string(first) + " to " + std::to_string(first + rows) + " lie past " +
                matrix.describe());
    require(matrix.numel() <= std::int64_t{std::numeric_limits<std::uint32_t>::max()},
            matrix.describe() + " exceeds the kernel's 32-bit indexing");
    const dk::AddRowsParams params{u32(first, "the first row"), u32(rows, "rows"),
                                   u32(width, "the width")};
    commands.barrier();
    commands.bind(dk::kAddRowsMatrix, matrix.address);
    commands.bind(dk::kAddRowsVector, vector.address);
    commands.bind_constant(dk::kAddRowsParams, params);
    commands.dispatch(kernels.add_rows, {groups(width, 64), params.rows, 1}, {64, 1, 1});
}

void encode_pool(const DurationKernels& kernels, CommandBuffer& commands, const TensorView& query,
                 const TensorView& query_weight, const TensorView& query_bias,
                 const TensorView& keys_values, const TensorView& output, std::int64_t heads) {
    require(query.rank == 1 && keys_values.rank == 2,
            "the query must be [width] and the keys and values [tokens, 2 width], not " +
                query.describe() + " and " + keys_values.describe());
    const std::int64_t width = query.dim(0);
    const std::int64_t tokens = keys_values.dim(0);
    check(query, {width}, "the query");
    check(query_weight, {width, width}, "the query weight");
    check(query_bias, {width}, "the query bias");
    check(keys_values, {tokens, 2 * width}, "the keys and values");
    check(output, {width}, "the output");
    require(heads >= 1 && width % heads == 0 && dk::kThreads % (width / heads) == 0,
            std::to_string(heads) + " heads of a width of " + std::to_string(width) +
                " do not give a head width dividing " + std::to_string(dk::kThreads));
    require(tokens >= 1 && tokens <= dk::kMaxTokens, "the attention takes 1 to " +
                                                         std::to_string(dk::kMaxTokens) +
                                                         " tokens, not " + std::to_string(tokens));
    const std::int64_t head_width = width / heads;
    const dk::PoolParams params{
        u32(width, "the width"), u32(head_width, "the head width"), u32(tokens, "tokens"),
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_width)))};
    commands.barrier();
    commands.bind(dk::kPoolQuery, query.address);
    commands.bind(dk::kPoolQueryWeight, query_weight.address);
    commands.bind(dk::kPoolQueryBias, query_bias.address);
    commands.bind(dk::kPoolKeysValues, keys_values.address);
    commands.bind(dk::kPoolOutput, output.address);
    commands.bind_constant(dk::kPoolParams, params);
    commands.dispatch(kernels.pool, {u32(heads, "heads"), 1, 1}, {dk::kThreads, 1, 1});
}

void encode_tail(const DurationKernels& kernels, CommandBuffer& commands, const TensorView& pooled,
                 const DurationTail& tail, const TensorView& result) {
    require(pooled.rank == 1 && tail.hidden_weight.rank == 2,
            "the pooled vector must be [width] and the hidden weight [hidden, width], not " +
                pooled.describe() + " and " + tail.hidden_weight.describe());
    const std::int64_t width = pooled.dim(0);
    const std::int64_t hidden = tail.hidden_weight.dim(0);
    require(width >= 1 && width <= dk::kThreads && hidden >= 1 && hidden <= dk::kThreads,
            "the tail takes widths of 1 to " + std::to_string(dk::kThreads) + ", not " +
                std::to_string(width) + " and " + std::to_string(hidden));
    check(pooled, {width}, "the pooled vector");
    check(tail.out_weight, {width, width}, "the output projection's weight");
    check(tail.out_bias, {width}, "the output projection's bias");
    check(tail.hidden_weight, {hidden, width}, "the hidden layer's weight");
    check(tail.hidden_bias, {hidden}, "the hidden layer's bias");
    check(tail.last_weight, {hidden}, "the output's weight");
    check(tail.last_bias, {1}, "the output's bias");
    check(result, {2}, "the result");
    const dk::TailParams params{u32(width, "the width"), u32(hidden, "the hidden width")};
    commands.barrier();
    commands.bind(dk::kTailPooled, pooled.address);
    commands.bind(dk::kTailOutWeight, tail.out_weight.address);
    commands.bind(dk::kTailOutBias, tail.out_bias.address);
    commands.bind(dk::kTailHiddenWeight, tail.hidden_weight.address);
    commands.bind(dk::kTailHiddenBias, tail.hidden_bias.address);
    commands.bind(dk::kTailLastWeight, tail.last_weight.address);
    commands.bind(dk::kTailLastBias, tail.last_bias.address);
    commands.bind(dk::kTailResult, result.address);
    commands.bind_constant(dk::kTailParams, params);
    commands.dispatch(kernels.tail, {1, 1, 1}, {dk::kThreads, 1, 1});
}

}  // namespace kinomtl::ltx2
