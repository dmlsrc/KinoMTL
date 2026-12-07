// Exact 3-D neighborhood attention (neighborhood_attention.metal) over token-major FP16 queries,
// keys and values on a frames x height x width grid, heads of 64 channels. Every query attends to
// the keys of its window, odd on each axis, which keeps its full size at the grid's edges by
// shifting inward: on an axis of length L the window of position i is [s, s + K) with
// s = clamp(i - K / 2, 0, L - K). The queries come scaled, so the softmax takes plain dot
// products. Every grid whose axes hold the window is computed, however narrow.
//
// Every encode function puts a barrier before its dispatch, so a sequence of them runs in order
// and each sees the writes of the ones before.
#pragma once

#include <cstdint>
#include <tuple>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// Extents along frames, height and width: a window's, a query block's or a grid's.
struct Extents3 {
    std::int64_t frames = 0;
    std::int64_t height = 0;
    std::int64_t width = 0;

    std::int64_t count() const noexcept { return frames * height * width; }
    bool operator==(const Extents3&) const = default;
};

// A call's row strides in elements, from one token's row to the next.
struct RowStrides {
    std::int64_t queries = 0;
    std::int64_t keys = 0;
    std::int64_t values = 0;
    std::int64_t output = 0;

    auto operator<=>(const RowStrides&) const = default;
};

class NeighborhoodAttention {
   public:
    // The two kernels, by the grids they take.
    enum class Kernel {
        runs,     // any window and grid: 32-query blocks over runs of 16 keys along the width
        patches,  // the 11 x 11 x 11 window on grids of at least 18 x 12 x 12
    };

    // An attention of `heads` heads of 64 channels over `window`, odd from 1 to 11 on each axis.
    // Its pipelines compile a call's row strides in, one per layout: build_for builds a call's
    // before any timed work, and encode builds it at the layout's first call otherwise.
    NeighborhoodAttention(runtime::Gpu& gpu, int heads, Extents3 window);

    // Builds the pipeline a call on `grid` with `strides` takes; any thread may (runtime::
    // run_concurrently).
    void build_for(Extents3 grid, RowStrides strides) const;

    // Encodes one call over the tokens of `grid`, every axis at least the window's: `queries`,
    // `keys`, `values` and `output`, FP16 [tokens, heads * 64] in raster order, token
    // (f height + h) width + w, channel head * 64 + d. Each has its own row stride, a multiple of
    // 4 elements, so a view of columns of a wider buffer serves, and is 8-byte aligned. The output
    // may be the queries themselves, the same address and row stride, and must not otherwise
    // share memory with an input. Throws kinomtl::Error, before encoding anything, for a call the
    // kernels do not take.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& queries,
                const runtime::TensorView& keys, const runtime::TensorView& values,
                const runtime::TensorView& output, Extents3 grid) const;

    // The kernel a call on `grid` runs.
    Kernel kernel_for(Extents3 grid) const noexcept;
    // The runs kernel's query block for this window: 32 queries.
    Extents3 run_block() const noexcept { return block_; }

    int heads() const noexcept { return heads_; }
    Extents3 window() const noexcept { return window_; }

   private:
    // The pipeline of `kernel` for `strides`, for grids narrower than a key run or not, built at
    // its first use.
    const runtime::Pipeline& pipeline_for(Kernel kernel, bool narrow, RowStrides strides) const;

    int heads_;
    Extents3 window_;
    Extents3 block_;
    const runtime::Library* library_;
    runtime::PipelineCache<std::tuple<Kernel, bool, RowStrides>> pipelines_;
};

}  // namespace kinomtl::kernels
