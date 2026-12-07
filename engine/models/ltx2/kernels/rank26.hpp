// LTX's video feed-forward, residual + gate * down(gelu(up(x))), through AlphaTensor's rank-26
// scheme for 2x4x4 block products (rank26_scheme.h): each of its two products runs as 26 block
// products where the dense product's blocks number 32, 18.75% fewer multiplications, for
// memory-bound passes over the operands' forms. A call runs:
//
//   weight forms  both layers' 26 forms, from their prepared FP16 weights
//   and for each chunk of rows:
//     left forms  the input rows' 26 forms
//     products    up's 26 FP16 block products into F32 (the product family, widths compiled in)
//     combine     up's output plus its bias through tanh GELU, written as down's 26 left forms
//     products    down's 26 block products
//     combine     down's output plus its bias, times the gate, plus the residual, in FP16
//
// The forms' FP16 rounding makes the result differ from the dense products' by rounding. Every
// encode puts a barrier before each of its dispatches.
#pragma once

#include <array>
#include <cstdint>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"

namespace kinomtl::ltx2 {

class Rank26FeedForward {
   public:
    // The fewest rows worth a call: below it the weight forms each call builds cost more than its
    // products save (measured at LTX's widths on the M1 Max).
    static constexpr std::int64_t kMinRows = 512;
    // Rows a chunk takes by default: as fast as longer chunks at LTX's widths, with less scratch.
    static constexpr std::int64_t kChunkRows = 2048;

    // Whether rows of `dim` features through an `inner`-wide hidden layer are widths this runs.
    static bool supports(std::int64_t dim, std::int64_t inner) noexcept {
        return dim > 0 && inner > 0 && dim % 128 == 0 && inner % 128 == 0;
    }

    // Builds the pipelines and the scratch for rows of `dim` features through an `inner`-wide
    // hidden layer, in chunks of up to `chunk_rows` rows, written in `output` (F16, or F32 for the
    // transformer's F32 hidden states); do this before any timed work. The widths must pass
    // supports() and chunk_rows must be a positive even number.
    Rank26FeedForward(runtime::Gpu& gpu, const kernels::ProductKernels& kernels, std::int64_t dim,
                      std::int64_t inner, std::int64_t chunk_rows,
                      runtime::DType output = runtime::DType::f16);

    // Encodes output = residual + gate * (down(gelu(up(input) + up's bias)) + down's bias) for
    // FP16 input rows [rows, dim] into output rows of the type it was made for: `up` dim to
    // inner in the nk layout, `down` inner to dim in nk_blocked over four input blocks, the
    // gate one row of dim F32 factors or 0 for none, the residual laid out as the output, in its
    // type, or null; the output may be the residual, not the input. Throws kinomtl::Error, before
    // encoding anything, for layers or rows it does not take.
    void encode(runtime::CommandBuffer& commands, const kernels::LinearWeights& up,
                const kernels::LinearWeights& down, const runtime::Signal& input,
                const runtime::Signal& output, std::uint64_t gate,
                const runtime::Signal* residual) const;

    // Builds the block products' pipelines encode() runs, which compile its widths in, so that a
    // later encode finds them built; from any thread (runtime::run_concurrently).
    void build_for() const;
    // The same for widths that pass supports(), before any instance is made.
    static void build_for(const kernels::ProductKernels& kernels, std::int64_t dim,
                          std::int64_t inner);

    std::int64_t dim() const noexcept { return dim_; }
    std::int64_t inner() const noexcept { return inner_; }
    std::int64_t chunk_rows() const noexcept { return chunk_rows_; }
    // Bytes of scratch it holds.
    std::size_t scratch_bytes() const noexcept;

   private:
    void encode_weight_forms(runtime::CommandBuffer& commands, std::uint64_t source,
                             std::uint64_t forms, std::int64_t block_rows,
                             std::int64_t block_columns, std::int64_t block_stride,
                             std::int64_t row_stride) const;

    const kernels::ProductKernels& kernels_;
    std::int64_t dim_;
    std::int64_t inner_;
    std::int64_t chunk_rows_;
    runtime::DType output_;
    runtime::Pipeline left_forms_;
    runtime::Pipeline weight_forms_;
    std::array<runtime::Pipeline, 2> gelu_forms_;                         // [bias]
    std::array<std::array<std::array<runtime::Pipeline, 2>, 2>, 2> out_;  // [bias][gate][residual]
    runtime::Buffer up_forms_;       // up's weight forms, [26][inner / 4][dim / 4]
    runtime::Buffer down_forms_;     // down's, [26][dim / 4][inner / 4]
    runtime::Buffer left_;           // a chunk's left forms, [26][chunk / 2][dim / 4]
    runtime::Buffer up_products_;    // F32 [26][chunk / 2][inner / 4]
    runtime::Buffer hidden_;         // down's left forms, [26][chunk / 2][inner / 4]
    runtime::Buffer down_products_;  // F32 [26][chunk / 2][dim / 4]
};

}  // namespace kinomtl::ltx2
