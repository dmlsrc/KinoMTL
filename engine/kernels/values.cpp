#include "engine/kernels/values.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/values.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace v = values;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::dtype_name;
using runtime::dtype_symbol;
using runtime::TensorView;

constexpr Require require("values: ");

// A dense view with a GPU address aligned to its type, seen as [rows, its last dimension].
struct Matrix {
    std::int64_t rows = 0;
    std::int64_t columns = 0;
};

Matrix matrix(const TensorView& view, const char* what) {
    require(view.rank >= 1 && view.is_dense() && view.address != 0 &&
                view.address % runtime::dtype_size(view.dtype) == 0,
            std::string("the ") + what +
                " must be dense, with a GPU address aligned to its type, " + "not " +
                view.describe());
    const std::int64_t columns = view.dim(-1);
    return {columns == 0 ? 0 : view.numel() / columns, columns};
}

}  // namespace

ValueKernels::ValueKernels(runtime::Gpu& gpu) {
    const runtime::PipelineRequest requests[] = {
        {&fill_zero_, "kinomtl_values_fill_zero", {}, v::kScanThreadgroupSize},
        {&first_nonfinite_[0], "kinomtl_values_first_nonfinite_f16", {}, v::kScanThreadgroupSize},
        {&first_nonfinite_[1], "kinomtl_values_first_nonfinite_f32", {}, v::kScanThreadgroupSize},
        {&maps_[0][0], "kinomtl_values_map_bf16_f16", {}, v::kMapThreadgroupSize},
        {&maps_[0][1], "kinomtl_values_map_bf16_f32", {}, v::kMapThreadgroupSize},
        {&maps_[1][0], "kinomtl_values_map_f16_f16", {}, v::kMapThreadgroupSize},
        {&maps_[1][1], "kinomtl_values_map_f16_f32", {}, v::kMapThreadgroupSize},
        {&maps_[2][0], "kinomtl_values_map_f32_f16", {}, v::kMapThreadgroupSize},
        {&maps_[2][1], "kinomtl_values_map_f32_f32", {}, v::kMapThreadgroupSize},
        {&silu_mul_, "kinomtl_values_silu_mul_f16", {}, v::kSiluMulThreadgroupSize},
    };
    gpu.library("values").build(requests);
}

const runtime::Pipeline& ValueKernels::first_nonfinite(DType values) const {
    require(values == DType::f16 || values == DType::f32,
            std::string("a scan reads F16 or F32, not ") + dtype_name(values));
    return first_nonfinite_[values == DType::f32 ? 1 : 0];
}

const runtime::Pipeline& ValueKernels::map(DType source, DType destination) const {
    require(source == DType::bf16 || source == DType::f16 || source == DType::f32,
            std::string("a map reads BF16, F16 or F32, not ") + dtype_name(source));
    require(destination == DType::f16 || destination == DType::f32,
            std::string("a map writes F16 or F32, not ") + dtype_name(destination));
    const std::size_t from = source == DType::bf16 ? 0 : source == DType::f16 ? 1 : 2;
    return maps_[from][destination == DType::f32 ? 1 : 0];
}

const runtime::Pipeline& ValueKernels::silu_mul() const { return silu_mul_; }

void encode_silu_mul(const ValueKernels& kernels, CommandBuffer& commands,
                     const TensorView& gate_up, const TensorView& output) {
    require(gate_up.dtype == DType::f16 && output.dtype == DType::f16 && gate_up.rank == 2 &&
                output.rank == 2 && gate_up.is_dense() && output.is_dense() &&
                gate_up.address != 0 && output.address != 0 && gate_up.address % 8 == 0 &&
                output.address % 8 == 0,
            "SiLU times up takes dense, 8-byte aligned F16 rows, not " + gate_up.describe() +
                " into " + output.describe());
    const std::int64_t rows = output.dim(0), hidden = output.dim(1);
    require(gate_up.dim(0) == rows && gate_up.dim(1) == 2 * hidden && hidden % 4 == 0,
            "SiLU times up takes [rows, 2 * hidden] into [rows, hidden], hidden a multiple of 4, "
            "not " +
                gate_up.describe() + " into " + output.describe());
    const v::SiluMulParams params{u32(rows, "SiLU rows"), u32(hidden / 4, "SiLU vectors")};
    if (params.rows == 0 || params.vectors == 0) {
        return;
    }
    commands.barrier();
    commands.bind(v::kSiluMulInput, gate_up.address);
    commands.bind(v::kSiluMulOutput, output.address);
    commands.bind_constant(v::kSiluMulParams, params);
    const std::uint32_t x = std::min<std::uint32_t>(params.vectors, v::kSiluMulThreadgroupSize);
    commands.dispatch(kernels.silu_mul(), {groups(params.vectors, x), params.rows, 1}, {x, 1, 1});
}

void encode_fill_zero(const ValueKernels& kernels, CommandBuffer& commands, std::uint64_t address,
                      std::int64_t words) {
    require(address != 0 && address % 4 == 0, "a zero fill needs a 4-byte aligned GPU address");
    const std::uint32_t count = u32(words, "words to zero");
    if (count == 0) {
        return;
    }
    commands.barrier();
    commands.bind(v::kFillOutput, address);
    commands.bind_constant(v::kFillCount, count);
    commands.dispatch(kernels.fill_zero(), {groups(count, v::kScanThreadgroupSize), 1, 1},
                      {v::kScanThreadgroupSize, 1, 1});
}

void encode_map(const ValueKernels& kernels, CommandBuffer& commands, const TensorView& source,
                const TensorView& destination, const ValueMap& map,
                std::span<const std::uint32_t> rows) {
    const Matrix from = matrix(source, "map's source");
    const Matrix to = matrix(destination, "map's destination");
    const bool gather = !rows.empty();
    if (gather) {
        require(from.columns == to.columns && static_cast<std::int64_t>(rows.size()) == to.rows,
                "a gather's rows must be as wide as the source's, one table entry each, not " +
                    std::to_string(rows.size()) + " entries for " + destination.describe() +
                    " from " + source.describe());
        require(std::ranges::all_of(
                    rows,
                    [&](std::uint32_t row) { return static_cast<std::int64_t>(row) < from.rows; }),
                "a gather's table names a row outside " + source.describe());
    } else {
        require(source.same_shape(destination), "a map's destination " + destination.describe() +
                                                    " must have the shape of " + source.describe());
    }
    const auto operation = [&] {
        switch (map.operation) {
            case ValueMap::Operation::add:
                return v::kMapAdd;
            case ValueMap::Operation::exp_add:
                return v::kMapExpAdd;
            default:
                return v::kMapCopy;
        }
    }();
    const v::MapParams params{u32(to.rows, "mapped rows"),
                              u32(to.columns, "mapped columns"),
                              u32(from.columns, "map's source row stride"),
                              operation,
                              gather ? 1u : 0u,
                              map.addend};
    const runtime::Pipeline& pipeline = kernels.map(source.dtype, destination.dtype);
    if (params.rows == 0 || params.columns == 0) {
        return;
    }
    const std::uint32_t x = std::min<std::uint32_t>(params.columns, v::kMapThreadgroupSize);
    commands.barrier();
    commands.bind(v::kMapSource, source.address);
    if (gather) {
        commands.bind_array(v::kMapRows, rows);
    } else {
        // The kernel declares the table, which it reads only for a gather: without one the slot
        // still needs an address it never reads, and the source's will do.
        commands.bind(v::kMapRows, source.address);
    }
    commands.bind(v::kMapOutput, destination.address);
    commands.bind_constant(v::kMapParams, params);
    commands.dispatch(pipeline, {groups(params.columns, x), params.rows, 1}, {x, 1, 1});
}

FiniteCheck::FiniteCheck(runtime::Gpu& gpu, const ValueKernels& kernels, int slots)
    : kernels_(kernels), slots_(slots) {
    require(slots > 0, "a finite check needs a slot");
    verdicts_ = runtime::shared_buffer(gpu, static_cast<std::size_t>(slots) * 4,
                                       runtime::Residency::activations, "finite check verdicts");
}

void FiniteCheck::encode(CommandBuffer& commands, const TensorView& values, int slot) const {
    require(slot >= 0 && slot < slots_, "a finite check has no slot " + std::to_string(slot));
    require((values.dtype == DType::f16 || values.dtype == DType::f32) && values.is_dense() &&
                values.address != 0 && values.address % runtime::dtype_size(values.dtype) == 0,
            "a finite check scans dense F16 or F32 with an aligned GPU address, not " +
                values.describe());
    require(values.numel() <= std::int64_t{std::numeric_limits<std::uint32_t>::max()},
            "a finite check scans fewer than 2^32 values, not " + values.describe());
    const auto count = static_cast<std::uint32_t>(values.numel());
    const std::uint64_t verdict = verdicts_.gpu_address() + static_cast<std::uint64_t>(slot) * 4;
    encode_fill_zero(kernels_, commands, verdict, 1);
    if (count == 0) {
        return;
    }
    const std::uint32_t threads = static_cast<std::uint32_t>(
        (std::uint64_t{count} + v::kScanPerThread - 1) / v::kScanPerThread);
    commands.barrier();
    commands.bind(v::kScanValues, values.address);
    commands.bind(v::kScanResult, verdict);
    commands.bind_constant(v::kScanCount, count);
    commands.dispatch(kernels_.first_nonfinite(values.dtype),
                      {groups(threads, v::kScanThreadgroupSize), 1, 1},
                      {v::kScanThreadgroupSize, 1, 1});
}

std::optional<std::int64_t> FiniteCheck::first(int slot) const {
    require(slot >= 0 && slot < slots_, "a finite check has no slot " + std::to_string(slot));
    const std::uint32_t verdict =
        verdicts_.bytes().values<std::uint32_t>()[static_cast<std::size_t>(slot)];
    if (verdict == 0) {
        return std::nullopt;
    }
    return std::int64_t{std::numeric_limits<std::uint32_t>::max()} - verdict;
}

}  // namespace kinomtl::kernels
