#include "engine/models/ltx2/kernels/gemma.hpp"

#include <span>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/rows.hpp"
#include "engine/models/ltx2/kernels/gemma.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::u32;
namespace g = gemma;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("gemma: ");

std::string name(DType dtype) { return std::string(runtime::dtype_name(dtype)); }

void require_type(DType dtype, const std::string& what) {
    require(dtype == DType::f32 || dtype == DType::f16,
            what + " is F32 or F16, not " + name(dtype));
}

void require_weight(const TensorView& weight, std::int64_t width) {
    require(weight.dtype == DType::f32 && weight.rank == 1 && weight.is_dense() &&
                weight.dim(0) == width && weight.address % 16 == 0,
            "the weight must be 16-byte aligned F32 [" + std::to_string(width) + "], not " +
                weight.describe());
}

// A row of `feature_dim` features' threadgroup, about four vectors a thread (rows.hpp).
kernels::RowThreads row_threads(int feature_dim) {
    return kernels::vector_row_threads(require, feature_dim, g::kMaxVectors,
                                       g::kMaxThreadgroupSize);
}

runtime::Pipeline row_pipeline(runtime::Gpu& gpu, const char* function, int feature_dim,
                               std::uint32_t threads, std::uint32_t held) {
    const runtime::FunctionConstant constants[] = {
        {g::kFeatureDimConstant, static_cast<std::uint32_t>(feature_dim)},
        {g::kVectorsConstant, held},
    };
    return gpu.library("ltx2_gemma").pipeline(function, constants, threads);
}

}  // namespace

GemmaNorm::GemmaNorm(runtime::Gpu& gpu, int feature_dim, DType input, DType output)
    : feature_dim_(feature_dim), input_(input), output_(output) {
    require_type(input, "the norm's input");
    require_type(output, "the norm's output");
    require(input == DType::f32 || output == DType::f16, "the norm writes F16 rows from F16 input");
    const kernels::RowThreads rows = row_threads(feature_dim);
    threadgroup_size_ = rows.threads;
    const char* function = input == DType::f16    ? "gemma_norm_f16_f16"
                           : output == DType::f16 ? "gemma_norm_f32_f16"
                                                  : "gemma_norm_f32_f32";
    pipeline_ = row_pipeline(gpu, function, feature_dim, threadgroup_size_, rows.held);
}

void GemmaNorm::encode(runtime::CommandBuffer& commands, const TensorView& input,
                       const TensorView& weight, const TensorView& output, float eps) const {
    kernels::require_rows(require, input, feature_dim_, input_, "the norm's input");
    kernels::require_rows(require, output, feature_dim_, output_, "the norm's output");
    require(output.dim(0) == input.dim(0), "the norm's output must have its input's rows");
    require_weight(weight, feature_dim_);
    require(eps > 0.0f, "the norm's eps must be positive");
    const g::NormParams params{u32(input.dim(0), "the row count"), eps, 1.0f};
    if (params.rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(g::kInput, input.address);
    commands.bind(g::kOutput, output.address);
    commands.bind(g::kWeight, weight.address);
    commands.bind_constant(g::kParams, params);
    commands.dispatch(pipeline_, {params.rows, 1, 1}, {threadgroup_size_, 1, 1});
}

GemmaResidualNorm::GemmaResidualNorm(runtime::Gpu& gpu, int feature_dim, DType stream)
    : feature_dim_(feature_dim), stream_(stream) {
    require_type(stream, "the residual stream");
    const kernels::RowThreads rows = row_threads(feature_dim);
    threadgroup_size_ = rows.threads;
    pipeline_ = row_pipeline(
        gpu, stream == DType::f32 ? "gemma_residual_norm_f32" : "gemma_residual_norm_f16",
        feature_dim, threadgroup_size_, rows.held);
}

void GemmaResidualNorm::encode(runtime::CommandBuffer& commands, const TensorView& y,
                               const TensorView& residual, const TensorView& weight,
                               const TensorView& output, float eps, float scale) const {
    kernels::require_rows(require, y, feature_dim_, DType::f32, "the normalized rows");
    kernels::require_rows(require, residual, feature_dim_, stream_, "the residual");
    kernels::require_rows(require, output, feature_dim_, stream_, "the output");
    require(residual.dim(0) == y.dim(0) && output.dim(0) == y.dim(0),
            "the residual and the output must have the normalized rows' count");
    require(output.address != y.address, "the output must not be the normalized rows");
    require_weight(weight, feature_dim_);
    require(eps > 0.0f, "the norm's eps must be positive");
    const g::NormParams params{u32(y.dim(0), "the row count"), eps, scale};
    if (params.rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(g::kInput, y.address);
    commands.bind(g::kResidual, residual.address);
    commands.bind(g::kOutput, output.address);
    commands.bind(g::kWeight, weight.address);
    commands.bind_constant(g::kParams, params);
    commands.dispatch(pipeline_, {params.rows, 1, 1}, {threadgroup_size_, 1, 1});
}

GemmaFeatures::GemmaFeatures(runtime::Gpu& gpu, int width, DType states)
    : width_(width), states_(states) {
    require_type(states, "the states");
    const kernels::RowThreads rows = row_threads(width);
    threadgroup_size_ = rows.threads;
    const bool f32 = states == DType::f32;
    inverse_rms_ = row_pipeline(gpu, f32 ? "gemma_inverse_rms_f32" : "gemma_inverse_rms_f16", width,
                                threadgroup_size_, rows.held);
    features_ =
        gpu.library("ltx2_gemma").pipeline(f32 ? "gemma_features_f32" : "gemma_features_f16");
}

void GemmaFeatures::encode(runtime::CommandBuffer& commands, const TensorView& states,
                           const TensorView& inverse, const TensorView& video,
                           const TensorView& audio, float eps, float video_scale,
                           float audio_scale) const {
    require(states.dtype == states_ && states.rank == 3 && states.is_dense() &&
                states.dim(2) == width_ && states.address % 16 == 0,
            "the states must be dense, 16-byte aligned " + name(states_) + " [layers, tokens, " +
                std::to_string(width_) + "], not " + states.describe());
    const std::int64_t layers = states.dim(0), tokens = states.dim(1);
    const auto state_rows = kernels::checked_product({layers, tokens}, "Gemma state rows");
    const auto feature_width = kernels::checked_product({width_, layers}, "Gemma feature width");
    require(inverse.dtype == DType::f32 && inverse.rank == 1 && inverse.is_dense() &&
                inverse.address % 4 == 0 && inverse.dim(0) == state_rows,
            "the inverse RMS must be dense, 4-byte aligned F32 [" + std::to_string(state_rows) +
                "], not " + inverse.describe());
    for (const TensorView* features : {&video, &audio}) {
        require(features->dtype == DType::f16 && features->rank == 2 && features->is_dense() &&
                    features->dim(0) == tokens && features->dim(1) == feature_width &&
                    features->address % 2 == 0,
                "the features must be dense F16 [" + std::to_string(tokens) + ", " +
                    std::to_string(feature_width) + "], not " + features->describe());
    }
    require(eps > 0.0f, "the norm's eps must be positive");
    const g::NormParams norm{u32(state_rows, "the state row count"), eps, 1.0f};
    const g::FeatureParams params{u32(tokens, "the token count"), u32(layers, "the layer count"),
                                  static_cast<std::uint32_t>(width_), video_scale, audio_scale};
    if (norm.rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(g::kInput, states.address);
    commands.bind(g::kInverse, inverse.address);
    commands.bind_constant(g::kParams, norm);
    commands.dispatch(inverse_rms_, {norm.rows, 1, 1}, {threadgroup_size_, 1, 1});
    commands.barrier();
    commands.bind(g::kInput, states.address);
    commands.bind(g::kInverse, inverse.address);
    commands.bind(g::kVideo, video.address);
    commands.bind(g::kAudio, audio.address);
    commands.bind_constant(g::kParams, params);
    constexpr std::uint32_t kThreads = 256;
    commands.dispatch(features_, {(params.width + kThreads - 1) / kThreads, params.tokens, 1},
                      {kThreads, 1, 1});
}

CausalAttention::CausalAttention(runtime::Gpu& gpu, int heads, int kv_heads, int head_dim)
    : heads_(heads), kv_heads_(kv_heads), head_dim_(head_dim) {
    require(head_dim == 256 || head_dim == 512,
            "the attention's heads are 256 or 512 wide, not " + std::to_string(head_dim));
    require(heads > 0 && kv_heads > 0 && heads % kv_heads == 0,
            "the key and value heads, " + std::to_string(kv_heads) + ", must divide the " +
                std::to_string(heads) + " query heads");
    const runtime::FunctionConstant constants[] = {
        {g::kHeadDimConstant, static_cast<std::uint32_t>(head_dim)},
        {g::kHeadsConstant, static_cast<std::uint32_t>(heads)},
        {g::kKvHeadsConstant, static_cast<std::uint32_t>(kv_heads)},
    };
    pipeline_ =
        gpu.library("ltx2_gemma").pipeline("gemma_attention", constants, 32 * g::kSimdGroups);
}

std::int64_t CausalAttention::padded_rows(std::int64_t tokens) {
    if (tokens < 0) {
        throw Error("Gemma attention needs a nonnegative token count");
    }
    const auto tiles = tokens / g::kKeyTile + (tokens % g::kKeyTile != 0);
    return kernels::checked_product({tiles, g::kKeyTile}, "Gemma padded token rows");
}

void CausalAttention::encode(runtime::CommandBuffer& commands, const TensorView& queries,
                             const TensorView& keys, const TensorView& values,
                             const TensorView& output, std::int64_t tokens, std::uint32_t window,
                             float scale) const {
    require(tokens > 0, "the attention needs tokens");
    const std::int64_t rows = padded_rows(tokens);
    const auto check = [&](const TensorView& view, int view_heads, const std::string& what) {
        require(view.dtype == DType::f16 && view.rank == 2 && view.is_dense() &&
                    view.dim(0) >= rows && view.dim(1) == view_heads * head_dim_ &&
                    view.address % 4 == 0,
                what + " must be dense F16 [at least " + std::to_string(rows) + ", " +
                    std::to_string(view_heads * head_dim_) + "], not " + view.describe());
    };
    check(queries, heads_, "the queries");
    check(keys, kv_heads_, "the keys");
    check(values, kv_heads_, "the values");
    check(output, heads_, "the output");
    require(window > 0, "the attention's window must be positive");
    const g::AttentionParams params{u32(tokens, "the token count"), window, scale};
    commands.barrier();
    commands.bind(g::kQueries, queries.address);
    commands.bind(g::kKeys, keys.address);
    commands.bind(g::kValues, values.address);
    commands.bind(g::kOutput, output.address);
    commands.bind_constant(g::kParams, params);
    commands.dispatch(
        pipeline_, {kernels::groups(tokens, g::kQueryRows), static_cast<std::uint32_t>(heads_), 1},
        {32 * g::kSimdGroups, 1, 1});
}

}  // namespace kinomtl::ltx2
