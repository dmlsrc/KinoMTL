// LTX's attention projections, output = input W^T + b, or residual + gate * (input W^T + b) for the
// output projections, through AlphaTensor's rank-26 scheme (rank26_scheme.h) in three tensor-axis
// layouts: 26 block products where the dense product's blocks number 32, for passes over the
// operands' forms. A call takes one or more layers of the same input rows and runs:
//
//   weight forms  each layer's 26 weight forms, from its prepared kn FP16 weight
//   and for each chunk of rows:
//     left forms  the input rows' 26 forms, once for all the call's layers
//     and for each layer:
//       products  26 FP16 block products into F32 (the product family, widths compiled in)
//       combine   the output blocks plus the bias, times the gate, plus the residual, rounded once
//
// Each products dispatch runs beside the memory-bound passes that do not need it, the next
// chunk's left forms and the previous products' combine, from two buffers of each; a barrier
// before each products dispatch and before the last combine orders the rest. The schedule gives
// the bits of one pass after another. The forms' FP16 rounding makes the result differ from the
// dense product's by rounding. One set's calls share its scratch, so they run one after another;
// a call starts behind a barrier.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class Rank26Projections {
   public:
    // Rows a chunk takes by default: the feed-forward's, measured as fast as longer chunks at
    // LTX's widths with less scratch.
    static constexpr std::int64_t kChunkRows = 2048;

    // A layout's block grid: A is m x k blocks, B k x n, the output m x n.
    struct Grid {
        int m = 0;
        int k = 0;
        int n = 0;
    };
    // The grid of "012" (A 2 x 4 blocks, B 4 x 4), "102" (4 x 2, 2 x 4) or "120" (4 x 4, 4 x 2);
    // throws kinomtl::Error for any other name.
    static Grid grid(std::string_view axes);
    // Whether `in` to `out` features are widths `axes` runs: blocks of whole 32-wide product tiles.
    static bool supports(std::string_view axes, std::int64_t in, std::int64_t out);
    // The layout a call of `rows` rows from `in` to `out` features runs fastest in, or empty where
    // the dense product is faster, as measured per call on the M1 Max at LTX's projections: 4096
    // to 4096 features, 012 from 512 rows and 102 from 3,072; 4096 to 2048, 012 from 512 and 120
    // from 4,096; 2048 to 4096, 102 from 4,096. Below those, a call's weight forms cost more than
    // its products save. The same holds for any square, narrowing or widening projection.
    static std::string_view layout(std::int64_t in, std::int64_t out, std::int64_t rows);

    // A kind of call: rows of `in` features to `out`, into `output` rows, F16 or F32, through up
    // to `layers` layers that share the call's input rows.
    struct Use {
        std::int64_t in = 0;
        std::int64_t out = 0;
        runtime::DType output = runtime::DType::f16;
        int layers = 1;
    };

    // One layer of a call: output = input W^T + b for `weights`, an `in` to `out` layer in the kn
    // layout, into output rows of a use's type; with a gate (one row of `out` F32 factors) and
    // a residual laid out as the output (which may be the output itself, not the input), output =
    // residual + gate * (input W^T + b).
    struct Layer {
        kernels::LinearWeights weights;
        runtime::Signal output;
        std::uint64_t gate = 0;
        const runtime::Signal* residual = nullptr;
    };

    // Builds the pipelines and the scratch for calls of the `uses` of up to `max_rows` rows, in
    // chunks of up to `chunk_rows` rows: the layouts layout() gives them at up to `max_rows` rows
    // or, given `layouts`, each of those that supports() a use's widths. A set whose uses never
    // reach a layout takes no call. Throws kinomtl::Error for an output other than F16 or F32, or
    // a named layout no use takes.
    Rank26Projections(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      std::span<const Use> uses, std::int64_t max_rows,
                      std::int64_t chunk_rows = kChunkRows,
                      std::span<const std::string_view> layouts = {});

    // Encodes the call of `layers`, all of one use's widths, on FP16 input rows [rows, in] through
    // the layout layout() gives its rows and widths, and returns true; or encodes nothing and
    // returns false where it gives none. Throws kinomtl::Error, before encoding anything, for a
    // call it was not built for: widths, output type or more layers than the use's.
    bool encode(runtime::CommandBuffer& commands, std::span<const Layer> layers,
                const runtime::Signal& input) const;
    // The same call through `axes`, one of the layouts it was built for, at any number of rows.
    void encode(runtime::CommandBuffer& commands, std::string_view axes,
                std::span<const Layer> layers, const runtime::Signal& input) const;
    // A call of one layer.
    bool encode(runtime::CommandBuffer& commands, const kernels::LinearWeights& weights,
                const runtime::Signal& input, const runtime::Signal& output, std::uint64_t gate = 0,
                const runtime::Signal* residual = nullptr) const;
    void encode(runtime::CommandBuffer& commands, std::string_view axes,
                const kernels::LinearWeights& weights, const runtime::Signal& input,
                const runtime::Signal& output, std::uint64_t gate = 0,
                const runtime::Signal* residual = nullptr) const;

    // Builds the block products' pipeline a call of `in` to `out` features through `axes` runs,
    // which compiles its widths in, so that a later encode finds it built; from any thread
    // (runtime::run_concurrently). Throws kinomtl::Error for a layout it was not built for.
    void build_for(std::string_view axes, std::int64_t in, std::int64_t out) const;
    // The same for a call through `axes` that supports() takes, before any instance is made.
    static void build_for(const kernels::ProductKernels& kernels, std::string_view axes,
                          std::int64_t in, std::int64_t out);

    // Whether it takes any call.
    bool empty() const noexcept { return layouts_.empty(); }
    // Bytes of scratch it holds: the weight forms of the largest call's layers, and two chunks'
    // left forms and two chunks' products.
    std::size_t scratch_bytes() const noexcept;

   private:
    struct Layout {
        std::string axes;
        Grid grid;
        runtime::Pipeline left_forms;
        runtime::Pipeline weight_forms;
        std::array<std::array<std::array<runtime::Pipeline, 2>, 2>, 2>
            combine;                    // [F32 output][bias][gate and residual]
        std::array<bool, 2> outputs{};  // [F32 output]: built for it
    };

    const Layout* find(std::string_view axes) const noexcept;

    const kernels::ProductKernels& kernels_;
    std::int64_t chunk_rows_;
    std::vector<Use> uses_;
    std::vector<Layout> layouts_;
    runtime::Buffer weight_forms_;
    runtime::Buffer left_;      // two chunks' left forms, left_bytes_ apart
    runtime::Buffer products_;  // two chunks' products, product_bytes_ apart
    std::int64_t left_bytes_ = 0;
    std::int64_t product_bytes_ = 0;
};

}  // namespace kinomtl::ltx2
