// The LTX diffusion video decoder's own kernels (diffusion_decoder.metal), FP16 rows in and out:
//
//   DiffusionRotary  the 3-D rotary embedding's FP32 angle tables for a decode's grids
//   DiffusionQk      an attention's queries and keys from its input rows: the Q and K products
//                    with their biases, the per-head RMSNorm, the query scale and the rotary
//                    embedding in the products' epilogue
//   ContextSharpening  an unsharp mask of each frame of the final stage's context
//
// Every encode function puts a barrier before its dispatch, so a sequence of them runs in order
// and each sees the writes of the ones before.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// A grid of tokens: frames, rows and columns, its tokens in that order.
using TokenGrid = std::array<std::int64_t, 3>;

// The 3-D rotary embedding's angles for every grid of up to `frames` x `height` x `width` tokens.
// For position p of an axis and pair i of its rotary channels, the frames' 8 pairs and the rows'
// and columns' 12 each, (cos, sin) of p * 10000^(-2i / d), d the axis's 16 or 24 channels,
// computed in double and rounded once to FP32. Positions count from 0 on each axis of a call's
// own grid, so one table serves every grid up to its size.
class DiffusionRotary {
   public:
    // Computes the tables into a new shared buffer. Throws kinomtl::Error for a side that is not
    // positive or is past the kernels' 32-bit table indices.
    DiffusionRotary(runtime::Gpu& gpu, std::int64_t frames, std::int64_t height,
                    std::int64_t width);

    std::uint64_t address() const noexcept { return buffer_.gpu_address(); }
    // Whether a call's grid fits the tables.
    bool covers(const TokenGrid& grid) const noexcept;
    // The rows' and columns' tables' first (cos, sin) pair, counted in pairs from address(); the
    // frames' table starts there.
    std::uint32_t rows_offset() const noexcept;
    std::uint32_t columns_offset() const noexcept;

   private:
    TokenGrid size_;
    runtime::Buffer buffer_;
};

class DiffusionQk {
   public:
    // The pass's pipelines, one per weight layout, width and row strides, which compile in, each
    // built at the first encode that needs it or ahead of it by build_for: time a run that
    // follows one encoding the same work.
    explicit DiffusionQk(runtime::Gpu& gpu);

    // Builds the pipeline encode() runs for `weights` on input rows `input_stride` apart into
    // queries and keys `query_stride` and `key_stride` apart, so that a later encode finds it
    // built. Any thread may call this (runtime::run_concurrently).
    const runtime::Pipeline& build_for(const kernels::LinearWeights& weights,
                                       std::int64_t input_stride, std::int64_t query_stride,
                                       std::int64_t key_stride) const;
    // The same before the weights bind: for a weight of `width` inputs in `layout`, kn or nk.
    const runtime::Pipeline& build_for(kernels::LinearLayout layout, std::int64_t width,
                                       std::int64_t input_stride, std::int64_t query_stride,
                                       std::int64_t key_stride) const;

    // Encodes `query` and `key` from `input`, all F16 [rows, width] views of rows with unit column
    // strides and row strides of their own, for the grid whose tokens the rows are, in order. For
    // each head of 64 channels the Q product of `weights` (a linear layer of width to 2 * width
    // outputs with biases, Q's outputs then K's, as an attention's qkv weight holds them, in its
    // kn or nk layout) is rounded to FP16 with its bias; normalized over the head with
    // `query_norm`, F16 [64], in FP32 with eps and rounded once; scaled by 1/8 in FP16; and
    // rotated by `rotary`'s angles for the token's frame, row and column, in FP32, and rounded:
    // channels [0, 16) by its frame, [16, 40) by its row and [40, 64) by its column, adjacent
    // channels a pair. The key is the same with K's product, `key_norm` and no scale. Throws
    // kinomtl::Error, before encoding anything, for views, weights, tables or a grid that do not
    // fit, or outputs that overlap each other or the input.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const kernels::LinearWeights& weights, const runtime::TensorView& query_norm,
                const runtime::TensorView& key_norm, const DiffusionRotary& rotary,
                const TokenGrid& grid, const runtime::TensorView& query,
                const runtime::TensorView& key, float eps = 1e-6f) const;

   private:
    const runtime::Pipeline& pipeline(bool transposed, std::uint32_t width,
                                      std::uint32_t input_stride,
                                      std::uint32_t output_stride) const;

    const runtime::Library* library_;
    runtime::PipelineCache<std::string> pipelines_;
};

// The final stage's context sharpened: c + amount (c - blur(c)) for each frame and channel of a
// channels-last context, blur a Gaussian over the frame's rows and columns with indices clamped to
// the frame, separable, its sums in FP32 and its result rounded once to FP16. A sharpening radius
// of r pixels is a sigma of r / 4 context cells.
class ContextSharpening {
   public:
    // Builds the pipelines, one for each reach of the taps; do this before any timed work.
    explicit ContextSharpening(runtime::Gpu& gpu);

    // The blur's taps for a standard deviation of `sigma` cells: exp(-i^2 / (2 sigma^2)) for i from
    // -r to r, r = max(1, ceil(3 sigma)), each divided by their sum in double and rounded to FP32.
    // Throws kinomtl::Error for a sigma that is not finite and positive or whose taps reach past
    // 6 cells, a radius of 8 pixels.
    static std::vector<float> taps(double sigma);

    // Encodes `output` from `input`, dense F16 rows [tokens, channels] of the grid's tokens in
    // order, channels a multiple of 4, and `output` of its shape apart from it: each value
    // sharpened with the taps of `sigma` and `amount`, a finite factor. Each thread walks
    // `segment_rows` rows of a column, all of them with 0. Throws kinomtl::Error, before encoding
    // anything, for views or a grid that do not fit.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& input,
                const TokenGrid& grid, const runtime::TensorView& output, double sigma,
                float amount, std::int64_t segment_rows = 0) const;

   private:
    std::vector<runtime::Pipeline> pipelines_;  // by the taps' reach, from 1
};

}  // namespace kinomtl::ltx2
