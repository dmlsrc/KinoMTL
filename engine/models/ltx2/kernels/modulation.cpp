#include "engine/models/ltx2/kernels/modulation.hpp"

#include <algorithm>
#include <span>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/rows.hpp"
#include "engine/models/ltx2/kernels/modulation.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::u32;
namespace m = modulation;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("modulation: ");

void require_modulation(const Modulation& modulation, std::int64_t width, const std::string& what) {
    require(modulation.address != 0 && modulation.address % 16 == 0,
            what + " must be a 16-byte aligned GPU address");
    require(modulation.row_stride >= 0 && modulation.row_stride % 4 == 0,
            what + "'s row stride must be a non-negative multiple of 4 floats, not " +
                std::to_string(modulation.row_stride));
    require(modulation.token_rows == 0 || modulation.token_rows % 4 == 0,
            what + "'s token rows must be 4-byte aligned");
    require(modulation.token_rows == 0 || modulation.row_stride >= width,
            what + " has token rows but rows " + std::to_string(modulation.row_stride) +
                " floats apart, closer than its width " + std::to_string(width));
}

}  // namespace

Modulate::Modulate(runtime::Gpu& gpu, int feature_dim, Norm norm, DType input)
    : feature_dim_(feature_dim), norm_(norm), input_(input) {
    require(input == DType::f16 || input == DType::f32,
            "modulation reads F16 or F32 rows, not " + std::string(runtime::dtype_name(input)));
    require(norm != Norm::rms_weighted || input == DType::f16,
            "the weighted norm reads F16 rows, not " + std::string(runtime::dtype_name(input)));
    // About four vectors a thread (rows.hpp); a row that one simdgroup holds within the kernel's
    // vectors takes one, and a threadgroup takes several such rows, which sum with simd_sum alone.
    kernels::RowThreads rows =
        kernels::vector_row_threads(require, feature_dim, m::kMaxVectors, m::kMaxThreadgroupSize);
    const std::int64_t vectors = feature_dim / 4;
    if (vectors <= std::int64_t{32} * m::kMaxVectors) {
        rows_per_threadgroup_ = m::kSimdRows;
        rows = {32u * m::kSimdRows, static_cast<std::uint32_t>((vectors + 31) / 32)};
    }
    threadgroup_size_ = rows.threads;
    const runtime::Library& library = gpu.library("ltx2_modulation");
    const char* function = input == DType::f32 ? "ltx_modulate_f32" : "ltx_modulate";
    for (const bool indexed : {false, true}) {
        const runtime::FunctionConstant constants[] = {
            {m::kFeatureDimConstant, static_cast<std::uint32_t>(feature_dim)},
            {m::kNormalizeConstant, norm == Norm::rms            ? m::kRmsNorm
                                    : norm == Norm::layer        ? m::kLayerNorm
                                    : norm == Norm::rms_weighted ? m::kWeightedRmsNorm
                                                                 : m::kNoNorm},
            {m::kIndexedConstant, indexed ? 1u : 0u},
            {m::kVectorsConstant, rows.held},
            {m::kRowsConstant, rows_per_threadgroup_},
        };
        (indexed ? indexed_ : shared_) = library.pipeline(function, constants, threadgroup_size_);
    }
}

void Modulate::encode(runtime::CommandBuffer& commands, const TensorView& input,
                      const TensorView& output, const Modulation& scale, const Modulation& shift,
                      float eps, const TensorView* weight) const {
    kernels::require_rows(require, input, feature_dim_, input_, "the input");
    kernels::require_rows(require, output, feature_dim_, DType::f16, "the output");
    require(input_ == DType::f16 || output.address != input.address,
            "the FP16 output cannot overwrite F32 input rows");
    require(output.dim(0) == input.dim(0), "the output must have the input's " +
                                               std::to_string(input.dim(0)) + " rows, not " +
                                               std::to_string(output.dim(0)));
    require_modulation(scale, feature_dim_, "the scale");
    require_modulation(shift, feature_dim_, "the shift");
    require(scale.row_stride == shift.row_stride && scale.token_rows == shift.token_rows,
            "the scale and shift must share their rows' stride and the tokens' rows");
    require(eps > 0.0f || norm_ == Norm::none, "the norm's eps must be positive");
    const bool weighted = norm_ == Norm::rms_weighted;
    require((weight != nullptr) == weighted, weighted ? "the weighted norm needs its weight"
                                                      : "only the weighted norm takes a weight");
    if (weighted) {
        require(weight->dtype == DType::f16 && weight->rank == 1 && weight->is_dense() &&
                    weight->dim(0) == feature_dim_ && weight->address % 8 == 0,
                "the weight must be dense, 8-byte aligned F16 [" + std::to_string(feature_dim_) +
                    "], not " + weight->describe());
    }
    const m::ModulateParams params{u32(input.dim(0), "the row count"),
                                   u32(scale.row_stride, "the modulation row stride"), eps};
    if (params.rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(m::kInput, input.address);
    commands.bind(m::kOutput, output.address);
    commands.bind(m::kScale, scale.address);
    commands.bind(m::kShift, shift.address);
    if (scale.token_rows != 0) {
        commands.bind(m::kTokenRows, scale.token_rows);
    }
    // Without a weight the slot still needs an address the kernel never reads; the input's will do.
    commands.bind(m::kWeight, weighted ? weight->address : input.address);
    commands.bind_constant(m::kParams, params);
    commands.dispatch(scale.token_rows != 0 ? indexed_ : shared_,
                      {kernels::groups(params.rows, rows_per_threadgroup_), 1, 1},
                      {threadgroup_size_, 1, 1});
}

ModulationTable::ModulationTable(runtime::Gpu& gpu)
    : from_half_(gpu.library("ltx2_modulation").pipeline("ltx_modulation_rows_half")),
      from_float_(gpu.library("ltx2_modulation").pipeline("ltx_modulation_rows_float")) {}

void ModulationTable::encode(runtime::CommandBuffer& commands, const TensorView& table,
                             const TensorView& embedding, int first, const TensorView& output,
                             Rows rows) const {
    require(table.dtype == DType::f32 && table.rank == 2 && table.is_dense(),
            "the table must be dense F32 [count, width], not " + table.describe());
    const std::int64_t count = table.dim(0), width = table.dim(1);
    require((embedding.dtype == DType::f16 || embedding.dtype == DType::f32) &&
                embedding.rank == 3 && embedding.is_dense() && embedding.dim(2) == width,
            "the embedding must be dense F16 or F32 [rows, count, " + std::to_string(width) +
                "], not " + embedding.describe());
    const std::int64_t used = rows == Rows::each ? count : 1;
    require(
        first >= 0 && used >= 0 && first <= embedding.dim(1) && used <= embedding.dim(1) - first,
        "the table's " + std::to_string(used) + " embedding rows from " + std::to_string(first) +
            " do not fit the embedding's " + std::to_string(embedding.dim(1)));
    require(
        output.dtype == DType::f32 && output.rank == 3 && output.is_dense() &&
            output.dim(0) == embedding.dim(0) && output.dim(1) == count && output.dim(2) == width,
        "the output must be dense F32 [" + std::to_string(embedding.dim(0)) + ", " +
            std::to_string(count) + ", " + std::to_string(width) + "], not " + output.describe());
    const m::RowsParams params{u32(width, "the width"),
                               u32(count, "the table's rows"),
                               u32(embedding.dim(0), "the embedding's rows"),
                               u32(embedding.dim(1), "the embedding's rows each"),
                               static_cast<std::uint32_t>(first),
                               rows == Rows::each ? 1u : 0u};
    if (params.width == 0 || params.count == 0 || params.rows == 0) {
        return;
    }
    const auto embedding_alignment = embedding.dtype == DType::f32 ? 4u : 2u;
    if (table.address % 4 != 0 || output.address % 4 != 0 ||
        embedding.address % embedding_alignment != 0) {
        throw Error("modulation: the table, embedding and output need scalar alignment");
    }
    commands.barrier();
    commands.bind(m::kTable, table.address);
    commands.bind(m::kEmbedding, embedding.address);
    commands.bind(m::kOutput, output.address);
    commands.bind_constant(m::kParams, params);
    const std::uint32_t x = std::min<std::uint32_t>(params.width, 256);
    commands.dispatch(embedding.dtype == DType::f16 ? from_half_ : from_float_,
                      {kernels::groups(params.width, x), params.count, params.rows}, {x, 1, 1});
}

HeadGate::HeadGate(runtime::Gpu& gpu)
    : pipeline_(gpu.library("ltx2_modulation").pipeline("ltx_head_gate")) {}

void HeadGate::encode(runtime::CommandBuffer& commands, const TensorView& input,
                      const TensorView& logits, const TensorView& output, int heads,
                      int head_dim) const {
    require(heads > 0 && head_dim > 0 && head_dim % 4 == 0,
            "heads must be positive and head_dim a positive multiple of 4, not " +
                std::to_string(heads) + " and " + std::to_string(head_dim));
    const std::int64_t width = std::int64_t{heads} * head_dim;
    kernels::require_rows(require, input, width, DType::f16, "the input");
    kernels::require_rows(require, output, width, DType::f16, "the output");
    require(output.dim(0) == input.dim(0), "the output must have the input's rows");
    require(logits.dtype == DType::f16 && logits.rank == 2 && logits.dim(0) == input.dim(0) &&
                logits.dim(1) == heads && logits.strides[1] == 1 && logits.strides[0] >= heads &&
                logits.address % 2 == 0,
            "the logits must be F16 [" + std::to_string(input.dim(0)) + ", " +
                std::to_string(heads) + "] with unit column stride, not " + logits.describe());
    const m::GateParams params{
        u32(input.dim(0), "the row count"), static_cast<std::uint32_t>(heads),
        static_cast<std::uint32_t>(head_dim), u32(logits.strides[0], "the logits' row stride")};
    if (params.rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(m::kInput, input.address);
    commands.bind(m::kOutput, output.address);
    commands.bind(m::kLogits, logits.address);
    commands.bind_constant(m::kParams, params);
    const auto vectors = u32(width / 4, "the head vectors");
    const std::uint32_t x = std::min<std::uint32_t>(vectors, 256);
    commands.dispatch(pipeline_, {kernels::groups(vectors, x), params.rows, 1}, {x, 1, 1});
}

KeyframeMarker::KeyframeMarker(runtime::Gpu& gpu)
    : f16_(gpu.library("ltx2_modulation").pipeline("ltx_keyframe_marker_f16")),
      f32_(gpu.library("ltx2_modulation").pipeline("ltx_keyframe_marker_f32")) {}

void KeyframeMarker::encode(runtime::CommandBuffer& commands, const TensorView& x,
                            const TensorView& embedding, std::int64_t first_a, std::int64_t count_a,
                            std::int64_t first_b, std::int64_t count_b) const {
    require(x.rank == 2 && (x.dtype == DType::f32 || x.dtype == DType::f16),
            "the marked rows must be F32 or F16 [rows, width], not " + x.describe());
    const std::int64_t width = x.dim(1);
    require(width > 0 && width % 4 == 0,
            "the width must be a positive multiple of 4, not " + std::to_string(width));
    kernels::require_rows(require, x, width, x.dtype, "the marked rows");
    require(embedding.dtype == DType::f16 && embedding.is_dense() && embedding.numel() == width &&
                embedding.address % 8 == 0,
            "the keyframe embedding must be dense, 8-byte aligned F16 of " + std::to_string(width) +
                " values, not " + embedding.describe());
    for (const auto& [first, count] : {std::pair{first_a, count_a}, std::pair{first_b, count_b}}) {
        require(first >= 0 && count >= 0 && first <= x.dim(0) && count <= x.dim(0) - first,
                "the " + std::to_string(count) + " marked rows from " + std::to_string(first) +
                    " are outside the " + std::to_string(x.dim(0)) + " rows");
    }
    const m::MarkerParams params{u32(width, "the width"), u32(first_a, "the first range's start"),
                                 u32(count_a, "the first range's rows"),
                                 u32(first_b, "the second range's start"),
                                 u32(count_b, "the second range's rows")};
    const std::uint32_t rows =
        u32(std::int64_t{params.count_a} + params.count_b, "the combined marker rows");
    if (rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(m::kOutput, x.address);
    commands.bind(m::kEmbedding, embedding.address);
    commands.bind_constant(m::kParams, params);
    const auto vectors = static_cast<std::uint32_t>(width / 4);
    const std::uint32_t threads = std::min<std::uint32_t>(vectors, 256);
    commands.dispatch(x.dtype == DType::f32 ? f32_ : f16_,
                      {kernels::groups(vectors, threads), rows, 1}, {threads, 1, 1});
}

}  // namespace kinomtl::ltx2
