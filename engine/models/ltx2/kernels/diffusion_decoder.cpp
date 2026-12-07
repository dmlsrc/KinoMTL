#include "engine/models/ltx2/kernels/diffusion_decoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/models/ltx2/kernels/diffusion_decoder.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

namespace d = diffusion_decoder;
using kernels::u32;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("diffusion decoder: ");

constexpr std::int64_t kTile = 32;
// Each axis's rotary channel pairs, and its channels.
constexpr std::array<std::int64_t, 3> kPairs = {d::kRotaryFrames / 2, d::kRotaryRows / 2,
                                                d::kRotaryColumns / 2};

std::string grid_text(const TokenGrid& grid) {
    return std::to_string(grid[0]) + " x " + std::to_string(grid[1]) + " x " +
           std::to_string(grid[2]);
}

// The row stride of `view`, F16 rows [rows, width] with a unit column stride and rows at least
// `width` apart, at a 2-byte aligned GPU address. Throws kinomtl::Error naming `what` otherwise.
std::int64_t row_stride(const TensorView& view, std::int64_t rows, std::int64_t width,
                        const std::string& what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.dim(0) == rows &&
                view.dim(1) == width && view.strides[1] == 1 && view.strides[0] >= width &&
                view.address != 0 && view.address % 2 == 0,
            what + " must be F16 rows [" + std::to_string(rows) + ", " + std::to_string(width) +
                "], at least a row apart, not " + view.describe());
    return view.strides[0];
}

// Whether F16 rows [rows, width] at `a` and `b`, row strides apart, share no element: their spans
// are apart, or rows of one stride interleave, each view's row in the other's gap.
bool disjoint(const TensorView& a, const TensorView& b, std::int64_t rows, std::int64_t width) {
    const auto span = [&](const TensorView& view) {
        return static_cast<std::uint64_t>(kernels::checked_sum(
                   {kernels::checked_product({rows - 1, view.strides[0]}, "a view's span"), width},
                   "a view's span")) *
               2;
    };
    const std::uint64_t low = std::min(a.address, b.address);
    const std::uint64_t high = std::max(a.address, b.address);
    const TensorView& first = a.address <= b.address ? a : b;
    if (low + span(first) <= high) {
        return true;
    }
    const std::int64_t stride = a.strides[0];
    if (b.strides[0] != stride || (high - low) % 2 != 0) {
        return false;
    }
    const auto column = static_cast<std::int64_t>((high - low) / 2) % stride;
    return width <= column && column + width <= stride;
}

}  // namespace

DiffusionRotary::DiffusionRotary(runtime::Gpu& gpu, std::int64_t frames, std::int64_t height,
                                 std::int64_t width)
    : size_{frames, height, width} {
    require(frames > 0 && height > 0 && width > 0,
            "the rotary tables need positive sides, not " + grid_text(size_));
    const std::int64_t pairs =
        kernels::checked_sum({kernels::checked_product({frames, kPairs[0]}, "rotary pairs"),
                              kernels::checked_product({height, kPairs[1]}, "rotary pairs"),
                              kernels::checked_product({width, kPairs[2]}, "rotary pairs")},
                             "rotary pairs");
    u32(pairs, "the rotary tables' pairs");
    buffer_ = runtime::shared_buffer(gpu, static_cast<std::size_t>(pairs) * 2 * sizeof(float),
                                     runtime::Residency::activations, "diffusion rotary tables");
    std::size_t at = 0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto channels = static_cast<double>(2 * kPairs.at(axis));
        for (std::int64_t position = 0; position < size_.at(axis); ++position) {
            for (std::int64_t i = 0; i < kPairs.at(axis); ++i) {
                const double frequency =
                    std::pow(10000.0, -2.0 * static_cast<double>(i) / channels);
                const double angle = static_cast<double>(position) * frequency;
                buffer_.bytes().store<float>(at++, static_cast<float>(std::cos(angle)));
                buffer_.bytes().store<float>(at++, static_cast<float>(std::sin(angle)));
            }
        }
    }
}

bool DiffusionRotary::covers(const TokenGrid& grid) const noexcept {
    return grid[0] <= size_[0] && grid[1] <= size_[1] && grid[2] <= size_[2];
}

std::uint32_t DiffusionRotary::rows_offset() const noexcept {
    return static_cast<std::uint32_t>(size_[0] * kPairs[0]);
}

std::uint32_t DiffusionRotary::columns_offset() const noexcept {
    return static_cast<std::uint32_t>(size_[0] * kPairs[0] + size_[1] * kPairs[1]);
}

DiffusionQk::DiffusionQk(runtime::Gpu& gpu) : library_(&gpu.library("ltx2_diffusion_decoder")) {}

const runtime::Pipeline& DiffusionQk::pipeline(bool transposed, std::uint32_t width,
                                               std::uint32_t input_stride,
                                               std::uint32_t output_stride) const {
    const std::string key = std::string(transposed ? "nk" : "kn") + " " + std::to_string(width) +
                            " " + std::to_string(input_stride) + " " +
                            std::to_string(output_stride);
    return pipelines_.get(key, [&] {
        const runtime::FunctionConstant constants[] = {
            {d::kQkTransposedConstant, transposed ? 1u : 0u},
            {d::kQkWidthConstant, width},
            {d::kQkInputStrideConstant, input_stride},
            {d::kQkOutputStrideConstant, output_stride},
        };
        return library_->pipeline("ltx_qk_norm_rope", constants, 4 * kTile);
    });
}

const runtime::Pipeline& DiffusionQk::build_for(const kernels::LinearWeights& weights,
                                                std::int64_t input_stride,
                                                std::int64_t query_stride,
                                                std::int64_t key_stride) const {
    return build_for(weights.layout, weights.in, input_stride, query_stride, key_stride);
}

const runtime::Pipeline& DiffusionQk::build_for(kernels::LinearLayout layout, std::int64_t width,
                                                std::int64_t input_stride,
                                                std::int64_t query_stride,
                                                std::int64_t key_stride) const {
    // Both outputs' row strides compile in when they agree.
    return pipeline(layout == kernels::LinearLayout::nk, u32(width, "the width"),
                    u32(kernels::i32(input_stride, "the input's row stride"), "stride"),
                    query_stride == key_stride
                        ? u32(kernels::i32(query_stride, "the query's row stride"), "stride")
                        : 0u);
}

void DiffusionQk::encode(runtime::CommandBuffer& commands, const TensorView& input,
                         const kernels::LinearWeights& weights, const TensorView& query_norm,
                         const TensorView& key_norm, const DiffusionRotary& rotary,
                         const TokenGrid& grid, const TensorView& query, const TensorView& key,
                         float eps) const {
    require(input.rank == 2, "the input must be rows [rows, width], not " + input.describe());
    const std::int64_t rows = input.dim(0), width = input.dim(1);
    require(width > 0 && width % d::kHeadDim == 0,
            "the width must be whole heads of 64, not " + std::to_string(width));
    const std::int64_t input_stride = row_stride(input, rows, width, "the input");
    const std::int64_t query_stride = row_stride(query, rows, width, "the query");
    const std::int64_t key_stride = row_stride(key, rows, width, "the key");
    weights.validate();
    require(weights.in == width && weights.out == 2 * width && weights.input_blocks == 1 &&
                (weights.layout == kernels::LinearLayout::kn ||
                 weights.layout == kernels::LinearLayout::nk) &&
                weights.bias() != 0,
            std::string(weights.label) + ": the Q and K weight must map " + std::to_string(width) +
                " inputs to " + std::to_string(2 * width) +
                " outputs with biases, in the kn or nk layout");
    for (const auto* norm : {&query_norm, &key_norm}) {
        require(norm->dtype == DType::f16 && norm->rank == 1 && norm->is_dense() &&
                    norm->dim(0) == d::kHeadDim && norm->address != 0 && norm->address % 2 == 0,
                "a head's norm weight must be dense F16 [64], not " + norm->describe());
    }
    require(grid[0] > 0 && grid[1] > 0 && grid[2] > 0 &&
                kernels::checked_product({grid[0], grid[1], grid[2]}, "the grid's tokens") == rows,
            "the grid " + grid_text(grid) + " does not hold " + std::to_string(rows) + " rows");
    require(rotary.covers(grid), "the rotary tables do not cover the grid " + grid_text(grid));
    require(eps > 0.0f, "the norm's eps must be positive");
    require(rows == 0 || (disjoint(input, query, rows, width) &&
                          disjoint(input, key, rows, width) && disjoint(query, key, rows, width)),
            "the query and key must not overlap each other or the input");
    // matmul2d takes 32-bit extents and strides; the grid counts row tiles in 32 bits.
    const d::QkParams params{u32(rows, "the rows"),
                             u32(width, "the width"),
                             u32(grid[1], "the grid's rows"),
                             u32(grid[2], "the grid's columns"),
                             u32(kernels::i32(input_stride, "the input's row stride"), "stride"),
                             u32(kernels::i32(query_stride, "the query's row stride"), "stride"),
                             u32(kernels::i32(key_stride, "the key's row stride"), "stride"),
                             rotary.rows_offset(),
                             rotary.columns_offset(),
                             eps};
    kernels::i32(rows + kTile, "the rows");
    kernels::i32(2 * width, "the Q and K outputs");
    if (rows == 0) {
        return;
    }
    commands.barrier();
    commands.bind(d::kQkInput, input.address);
    commands.bind(d::kQkWeight, weights.address());
    commands.bind(d::kQkBias, weights.bias());
    commands.bind(d::kQkQueryNorm, query_norm.address);
    commands.bind(d::kQkKeyNorm, key_norm.address);
    commands.bind(d::kQkRotary, rotary.address());
    commands.bind(d::kQkQuery, query.address);
    commands.bind(d::kQkKey, key.address);
    commands.bind_constant(d::kQkParams, params);
    const runtime::Pipeline& chosen = build_for(weights, input_stride, query_stride, key_stride);
    commands.dispatch(chosen,
                      {static_cast<std::uint32_t>(width / d::kHeadDim),
                       kernels::groups(rows, static_cast<std::uint32_t>(kTile)), 1},
                      {4 * kTile, 1, 1});
}

ContextSharpening::ContextSharpening(runtime::Gpu& gpu) {
    // One pipeline per reach, from 1, built at once.
    constexpr std::size_t kReaches = d::kMaxSharpenRadius;
    std::array<std::array<runtime::FunctionConstant, 1>, kReaches> constants{};
    std::array<runtime::PipelineRequest, kReaches> requests{};
    pipelines_.resize(kReaches);
    for (std::size_t index = 0; index < kReaches; ++index) {
        constants[index] = {{{d::kSharpenRadiusConstant, static_cast<std::uint32_t>(index + 1)}}};
        requests[index] = {&pipelines_[index], "ltx_context_sharpen", constants[index],
                           d::kSharpenThreadgroupSize};
    }
    gpu.library("ltx2_diffusion_decoder").build(requests);
}

std::vector<float> ContextSharpening::taps(double sigma) {
    require(std::isfinite(sigma) && sigma > 0.0,
            "the sharpening's sigma must be finite and positive, not " + std::to_string(sigma));
    const double reach = std::max(1.0, std::ceil(3.0 * sigma));
    require(reach <= static_cast<double>(d::kMaxSharpenRadius),
            "a sigma of " + std::to_string(sigma) + " cells reaches past " +
                std::to_string(static_cast<int>(d::kMaxSharpenRadius)) + " cells");
    const auto radius = static_cast<int>(reach);
    std::vector<double> weights;
    double total = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        weights.push_back(std::exp(-static_cast<double>(i * i) / (2.0 * sigma * sigma)));
        total += weights.back();
    }
    std::vector<float> taps;
    for (const double weight : weights) {
        taps.push_back(static_cast<float>(weight / total));
    }
    return taps;
}

void ContextSharpening::encode(runtime::CommandBuffer& commands, const TensorView& input,
                               const TokenGrid& grid, const TensorView& output, double sigma,
                               float amount, std::int64_t segment_rows) const {
    const std::vector<float> weights = taps(sigma);
    require(std::isfinite(amount), "the sharpening's amount must be finite");
    require(input.dtype == DType::f16 && input.rank == 2 && input.is_dense() && input.dim(1) > 0 &&
                input.dim(1) % 4 == 0 && input.address % 8 == 0,
            "the context must be dense, 8-byte aligned F16 [tokens, channels], channels a "
            "multiple of 4, not " +
                input.describe());
    require(output.dtype == DType::f16 && output.is_dense() && output.same_shape(input) &&
                output.address % 8 == 0,
            "the sharpened context must be dense, 8-byte aligned F16 " + input.describe() +
                ", not " + output.describe());
    const std::int64_t tokens = input.dim(0), channels = input.dim(1);
    require(
        grid[0] > 0 && grid[1] > 0 && grid[2] > 0 &&
            kernels::checked_product({grid[0], grid[1], grid[2]}, "the grid's tokens") == tokens,
        "the grid " + grid_text(grid) + " does not hold " + std::to_string(tokens) + " tokens");
    const std::uint64_t bytes = static_cast<std::uint64_t>(
        kernels::checked_product({tokens, channels, 2}, "the context's bytes"));
    require(input.address + bytes <= output.address || output.address + bytes <= input.address,
            "the sharpened context must not overlap the context");
    require(segment_rows >= 0, "a thread's rows cannot be negative");
    const std::int64_t rows = segment_rows == 0 ? grid[1] : std::min(segment_rows, grid[1]);
    d::SharpenParams params{u32(grid[0], "the frames"),
                            u32(grid[1], "the rows"),
                            u32(grid[2], "the columns"),
                            u32(channels / 4, "the channels"),
                            u32(rows, "a thread's rows"),
                            amount,
                            {}};
    std::ranges::copy(weights, std::begin(params.taps));
    const std::int64_t row_quads =
        kernels::checked_product({grid[2], channels / 4}, "a row's channel quads");
    if (tokens == 0) {
        return;
    }
    commands.barrier();
    commands.bind(d::kSharpenInput, input.address);
    commands.bind(d::kSharpenOutput, output.address);
    commands.bind_constant(d::kSharpenParams, params);
    const auto radius = static_cast<std::size_t>((weights.size() - 1) / 2);
    commands.dispatch(pipelines_.at(radius - 1),
                      {kernels::groups(row_quads, d::kSharpenThreadgroupSize),
                       kernels::groups(grid[1], static_cast<std::uint32_t>(rows)), params.frames},
                      {d::kSharpenThreadgroupSize, 1, 1});
}

}  // namespace kinomtl::ltx2
