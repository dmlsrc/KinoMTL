#include "engine/kernels/neighborhood_attention.hpp"

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <string>
#include <tuple>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/neighborhood_attention.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace n = neighborhood_attention;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("neighborhood attention: ");

// The largest row stride: a run's 16 rows then lie within 32-bit element offsets of its first.
constexpr std::int64_t kMaxRowStride = std::int64_t{1} << 27;

std::string text(Extents3 extents) {
    return std::to_string(extents.frames) + "x" + std::to_string(extents.height) + "x" +
           std::to_string(extents.width);
}

// The runs kernel's 32-query block for a window: measured fastest at the windows LTX's diffusion
// decoder uses, otherwise four frames by a row pair for wide windows and by a row for the rest. A
// block's width and the window's, less one, fit one 16-key run.
Extents3 block_for(Extents3 window) {
    if (window == Extents3{3, 7, 7}) {
        return {2, 2, 8};
    }
    if (window == Extents3{3, 5, 5}) {
        return {1, 4, 8};
    }
    return window.width > 9 ? Extents3{4, 2, 4} : Extents3{4, 1, 8};
}

bool odd_window_side(std::int64_t side) {
    return side >= 1 && side <= n::kMaxWindow && side % 2 == 1;
}

void require_rows(const TensorView& view, std::int64_t tokens, std::int64_t width,
                  const std::string& what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.dim(0) == tokens &&
                view.dim(1) == width && view.strides[1] == 1 && view.strides[0] >= width &&
                view.strides[0] % 4 == 0 && view.strides[0] <= kMaxRowStride && view.address != 0 &&
                view.address % 8 == 0,
            what + " must be 8-byte aligned F16 [" + std::to_string(tokens) + ", " +
                std::to_string(width) + "] rows at a stride of a multiple of 4 elements up to " +
                std::to_string(kMaxRowStride) + ", not " + view.describe() + " at stride " +
                std::to_string(view.strides[0]));
}

// The byte past a row view's last element.
std::uint64_t end_of(const TensorView& view) {
    return view.address +
           2 * static_cast<std::uint64_t>((view.dim(0) - 1) * view.strides[0] + view.dim(1));
}

// Whether two FP16 row views may share a byte: their spans meet, unless both repeat at one row
// stride with their columns apart within it, as column ranges of one wider buffer are.
bool share_memory(const TensorView& a, const TensorView& b) {
    if (end_of(a) <= b.address || end_of(b) <= a.address) {
        return false;
    }
    if (a.strides[0] != b.strides[0]) {
        return true;
    }
    const auto period = static_cast<std::uint64_t>(2 * a.strides[0]);
    const std::uint64_t shift = b.address >= a.address
                                    ? (b.address - a.address) % period
                                    : (period - (a.address - b.address) % period) % period;
    return !(shift >= static_cast<std::uint64_t>(2 * a.dim(1)) &&
             shift + static_cast<std::uint64_t>(2 * b.dim(1)) <= period);
}

}  // namespace

NeighborhoodAttention::NeighborhoodAttention(runtime::Gpu& gpu, int heads, Extents3 window)
    : heads_(heads),
      window_(window),
      block_(block_for(window)),
      library_(&gpu.library("neighborhood_attention")) {
    require(heads > 0 && std::int64_t{heads} * n::kHeadDim <= kMaxRowStride,
            "heads must be from 1 to " + std::to_string(kMaxRowStride / n::kHeadDim) + ", not " +
                std::to_string(heads));
    require(odd_window_side(window.frames) && odd_window_side(window.height) &&
                odd_window_side(window.width),
            "the window must be odd from 1 to " + std::to_string(n::kMaxWindow) +
                " on each axis, not " + text(window));
}

void NeighborhoodAttention::build_for(Extents3 grid, RowStrides strides) const {
    const std::int64_t width = std::int64_t{heads_} * n::kHeadDim;
    for (const std::int64_t stride :
         {strides.queries, strides.keys, strides.values, strides.output}) {
        require(stride >= width && stride % 4 == 0 && stride <= kMaxRowStride,
                "a row stride must be a multiple of 4 elements from " + std::to_string(width) +
                    " to " + std::to_string(kMaxRowStride) + ", not " + std::to_string(stride));
    }
    (void)pipeline_for(kernel_for(grid), grid.width < n::kKeyRun, strides);
}

const runtime::Pipeline& NeighborhoodAttention::pipeline_for(Kernel kernel, bool narrow,
                                                             RowStrides strides) const {
    const bool patches = kernel == Kernel::patches;
    const std::tuple key{kernel, narrow && !patches, strides};
    return pipelines_.get(key, [&] {
        const runtime::FunctionConstant constants[] = {
            {n::kQueryStrideConstant, u32(strides.queries, "the queries' row stride")},
            {n::kKeyStrideConstant, u32(strides.keys, "the keys' row stride")},
            {n::kValueStrideConstant, u32(strides.values, "the values' row stride")},
            {n::kOutputStrideConstant, u32(strides.output, "the output's row stride")},
            {n::kWindowFramesConstant, static_cast<std::uint32_t>(window_.frames)},
            {n::kWindowHeightConstant, static_cast<std::uint32_t>(window_.height)},
            {n::kWindowWidthConstant, static_cast<std::uint32_t>(window_.width)},
            {n::kBlockFramesConstant, static_cast<std::uint32_t>(block_.frames)},
            {n::kBlockHeightConstant, static_cast<std::uint32_t>(block_.height)},
            {n::kBlockWidthConstant, static_cast<std::uint32_t>(block_.width)},
            {n::kNarrowConstant, std::get<1>(key) ? 1u : 0u},
        };
        // The patches kernel takes the strides alone.
        const std::span<const runtime::FunctionConstant> used =
            patches ? std::span(constants).first(4) : std::span(constants);
        return library_->pipeline(
            patches ? "neighborhood_attention_patches" : "neighborhood_attention_runs", used,
            n::kThreads);
    });
}

NeighborhoodAttention::Kernel NeighborhoodAttention::kernel_for(Extents3 grid) const noexcept {
    return window_ == Extents3{n::kPatchWindow, n::kPatchWindow, n::kPatchWindow} &&
                   grid.frames >= n::kPatchMinFrames && grid.height >= n::kPatchMinSide &&
                   grid.width >= n::kPatchMinSide
               ? Kernel::patches
               : Kernel::runs;
}

void NeighborhoodAttention::encode(runtime::CommandBuffer& commands, const TensorView& queries,
                                   const TensorView& keys, const TensorView& values,
                                   const TensorView& output, Extents3 grid) const {
    require(
        grid.frames >= window_.frames && grid.height >= window_.height &&
            grid.width >= window_.width,
        "every axis of the grid must hold the window's " + text(window_) + ", not " + text(grid));
    // The kernels' token indices are 32-bit ints.
    const std::int64_t tokens = checked_product({grid.frames, grid.height, grid.width}, "a grid");
    require(tokens <= std::numeric_limits<std::int32_t>::max(),
            "a grid holds at most " + std::to_string(std::numeric_limits<std::int32_t>::max()) +
                " tokens, not " + std::to_string(tokens));
    const std::int64_t width = std::int64_t{heads_} * n::kHeadDim;
    require_rows(queries, tokens, width, "the queries");
    require_rows(keys, tokens, width, "the keys");
    require_rows(values, tokens, width, "the values");
    require_rows(output, tokens, width, "the output");
    const bool over_queries =
        output.address == queries.address && output.strides[0] == queries.strides[0];
    require(over_queries || !share_memory(output, queries),
            "the output must be the queries, at their address and row stride, or apart from them");
    require(!share_memory(output, keys) && !share_memory(output, values),
            "the output must not share memory with the keys or values");

    const bool patches = kernel_for(grid) == Kernel::patches;
    const Extents3 block =
        patches ? Extents3{n::kPatchFrames, n::kPatchSide, n::kPatchSide} : block_;
    const std::uint32_t frame_blocks = groups(grid.frames, u32(block.frames, "a block's frames"));
    const n::Params params{
        u32(grid.frames, "the grid's frames"),
        u32(grid.height, "the grid's height"),
        u32(grid.width, "the grid's width"),
        frame_blocks,
    };
    const runtime::Pipeline& pipeline =
        pipeline_for(kernel_for(grid), grid.width < n::kKeyRun,
                     {queries.strides[0], keys.strides[0], values.strides[0], output.strides[0]});
    commands.barrier();
    commands.bind(n::kQueries, queries.address);
    commands.bind(n::kKeys, keys.address);
    commands.bind(n::kValues, values.address);
    commands.bind(n::kOutput, output.address);
    commands.bind_constant(n::kParams, params);
    commands.dispatch(
        pipeline,
        {groups(grid.width, u32(block.width, "a block's width")),
         groups(grid.height, u32(block.height, "a block's height")),
         u32(checked_product({frame_blocks, heads_}, "the threadgroups along frames and heads"),
             "the threadgroups along frames and heads")},
        {n::kThreads, 1, 1});
}

}  // namespace kinomtl::kernels
