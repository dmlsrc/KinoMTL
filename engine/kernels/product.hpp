// The product kernels (product.metal) on the host: sums of products over shifted windows of rows
// on MPP matmul2d, and the weight rearrangement they read, on which linear layers and 1D
// convolutions run (engine/layers/). Their data is time-major Signals (runtime/tensor.hpp).
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.h"
#include "engine/kernels/values.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// What a product does after its sum, in this order, in FP32 before its one rounding.
struct ProductEpilogue {
    bool bias = false;   // add the bias
    bool gelu = false;   // tanh GELU
    bool silu = false;   // SiLU, x / (1 + exp(-x)); not with GELU
    bool gate = false;   // multiply by ProductCall::gate's row for the output row
    int residuals = 0;   // add this many residual signals, 0 to 2
    bool scale = false;  // multiply by ProductCall::scale
    bool clip = false;   // clamp a finite value to [-1, 1]
    bool log = false;    // take log(max(value, ProductCall::log_floor))

    bool operator==(const ProductEpilogue&) const = default;
};

// A product's widths, compiled into its pipeline: N, K and the row strides of A and C. The row
// count stays a run-time parameter.
struct ProductWidths {
    std::int64_t columns = 0;
    std::int64_t depth = 0;
    std::int64_t a_row_stride = 0;
    std::int64_t c_row_stride = 0;
};

// The family's pipelines: for products, one per operand types, output type, B layout, epilogue
// and, when compiled in, widths, each built on first use; for the weight rearrangement, one per
// source and destination type and transposition, all built at once when the family is made. A
// product's is built at the first encode that needs it, or ahead of it on any thread
// (product_pipeline, layers::Linear::build_for), so time a run that follows one encoding the same
// work.
class ProductKernels {
   public:
    explicit ProductKernels(runtime::Gpu& gpu);

    // Products of A and B into C, B as [K][N] or, transposed, [N][K], with `widths` compiled in
    // or, without, read at run time. Throws kinomtl::Error for a combination the family lacks.
    // With `placed`, each output lands where a product::Placement puts it.
    const runtime::Pipeline& product(runtime::DType a, runtime::DType b, runtime::DType c,
                                     const ProductEpilogue& epilogue, bool transposed_b = false,
                                     const ProductWidths* widths = nullptr,
                                     bool placed = false) const;
    // The weight rearrangement from `source` (BF16, F16, F32 or F8) to `destination` (F16 or F32)
    // elements: the gather, or with `transpose` the tiled transpose that a rearrangement which
    // only transposes runs.
    const runtime::Pipeline& weights(runtime::DType source, runtime::DType destination,
                                     bool transpose = false) const;

   private:
    const runtime::Library* library_;
    runtime::PipelineCache<std::string> pipelines_;
};

// Zeros a signal's guard rows on both sides. A buffer that held signals of other widths keeps
// their values where a narrower signal's guards now lie; clear them before a layer reads them.
void encode_clear_guards(const ValueKernels& values, runtime::CommandBuffer& commands,
                         const runtime::Signal& signal);

// One product dispatch, as product.h defines it: addresses, types, extents, strides in elements,
// the tap and group tables (copied into the command buffer), and the epilogue.
struct ProductCall {
    runtime::DType a_dtype = runtime::DType::f32;
    runtime::DType b_dtype = runtime::DType::f32;
    runtime::DType c_dtype = runtime::DType::f32;
    std::uint64_t a = 0;
    std::uint64_t b = 0;
    std::uint64_t c = 0;
    std::uint64_t bias = 0;  // F32 [N]
    std::uint64_t residual = 0;
    std::uint64_t residual2 = 0;
    std::uint64_t gate = 0;    // F32 rows of N factors, gate_row_stride apart
    std::int64_t rows = 0;     // M
    std::int64_t columns = 0;  // N
    std::int64_t depth = 0;    // K
    std::int64_t a_row_stride = 0;
    std::int64_t c_row_stride = 0;
    std::int64_t gate_row_stride = 0;  // 0: one row of factors for every output row
    bool transposed_b = false;         // each tap's B is [N][K], not [K][N]
    bool fixed_widths = false;         // compile N, K and the row strides into the pipeline
    float scale = 1.0f;
    float log_floor = 1e-5f;
    std::span<const product::Group> groups;
    std::span<const product::Tap> taps;
    ProductEpilogue epilogue;
    // Outputs stored where this puts them instead of in rows c_row_stride apart: one group at
    // offset 0, with no residual or gate. Null for rows.
    const product::Placement* placement = nullptr;
};

// The pipeline encode_product runs `call` with, built if no call has needed it yet: it reads the
// call's types, layout, epilogue, placement and, when compiled in, widths, and no address.
const runtime::Pipeline& product_pipeline(const ProductKernels& kernels, const ProductCall& call);

// Encodes one product. Throws kinomtl::Error for empty or inconsistent tables, a missing operand,
// extents outside the kernel's 32-bit counts, or a placement that does not fit its columns.
void encode_product(const ProductKernels& kernels, runtime::CommandBuffer& commands,
                    const ProductCall& call);

// How ProductWeights gathers a weight into B: slot s's [depth][columns] matrix holds source tap
// slot_taps[s] (-1 for zeros), row k from input channel input_order[k] (the identity if empty),
// reading element (n, k, j) of the source at n * stride_n + k * stride_k + j * stride_j. A product
// reads the matrices as [K][N], or with `transposed` as [N][K]: then depth counts the product's
// N and columns its K, and the strides name them the other way round.
struct WeightLayout {
    std::int64_t depth = 0;    // K, or N when transposed
    std::int64_t columns = 0;  // N, or K when transposed
    std::int64_t stride_n = 0;
    std::int64_t stride_k = 0;
    std::int64_t stride_j = 0;
    std::vector<int> slot_taps;
    std::vector<std::uint32_t> input_order;
    bool transposed = false;
};

// A [rows][columns] tensor written whole into a dense destination of the same shape, as an
// adapter's preparation reads a weight laid out as the product's [N][K]: N the rows, K the columns.
WeightLayout dense_layout(const runtime::TensorView& matrix);

// An optional writer for a product's owned weight storage, and its bias's, which it is offered
// under the weight's label and ".bias" as the [1, n] F32 destination of a dense layout. Returning
// true registers a deferred write into `destination` and replaces the ordinary gather or copy. It
// does not submit GPU work; the caller must submit the registered writes before any product reads
// the weights. The source and destination views are borrowed; the dense [slots * depth, columns]
// destination remains owned by ProductWeights.
class WeightPreparation {
   public:
    virtual ~WeightPreparation() = default;
    virtual bool prepare(std::string_view label, const runtime::TensorView& original,
                         const WeightLayout& layout, const runtime::TensorView& destination) = 0;
};

// A weight rearranged once into the B layout, F32 or F16, with its bias in F32 if it has one. Its
// source is BF16, F16 or F32, or for F16 weights F8 (E4M3 or E5M2) with its `scale`: each byte
// decoded exactly and multiplied by the scale in FP32 before its one rounding.
class ProductWeights {
   public:
    ProductWeights(runtime::Gpu& gpu, const ProductKernels& kernels,
                   const runtime::TensorView& source, const WeightLayout& layout,
                   runtime::DType dtype, const runtime::TensorView* bias, std::string_view label,
                   float scale = 1.0f);

    // Registers an optional writer or encodes the rearrangement. Submit both before the first
    // product that reads the weights. The preparation callback is not retained.
    void prepare(runtime::CommandBuffer& commands, WeightPreparation* preparation = nullptr) const;
    // Points the weights at `source`, of the shape they were made from, with `scale` for an F8
    // one, and at `bias`, given exactly when they have one, keeping their storage: the next
    // prepare() writes it from them, under `label`. Work already encoded keeps what it read.
    // Throws kinomtl::Error, before changing anything, for a source or bias that does not fit.
    void rebind(const runtime::TensorView& source, const runtime::TensorView* bias,
                std::string_view label, float scale = 1.0f);

    runtime::DType dtype() const noexcept { return dtype_; }
    std::int64_t depth() const noexcept { return layout_.depth; }
    std::int64_t columns() const noexcept { return layout_.columns; }
    std::size_t slots() const noexcept { return layout_.slot_taps.size(); }
    bool transposed() const noexcept { return layout_.transposed; }
    std::uint64_t address() const noexcept { return matrices_.gpu_address(); }
    // The bias's address, or 0 without one.
    std::uint64_t bias() const noexcept { return bias_.valid() ? bias_.gpu_address() : 0; }
    std::size_t bytes() const noexcept { return matrices_.size(); }
    // Element offset of slot s's matrix.
    std::uint32_t slot_offset(std::size_t slot) const;

   private:
    const ProductKernels& kernels_;
    runtime::TensorView source_;
    WeightLayout layout_;
    runtime::DType dtype_;
    std::string label_;
    runtime::Buffer matrices_;         // [slots][K][N]
    runtime::Buffer bias_;             // F32 [N], copied on the GPU as prepare() runs
    runtime::TensorView bias_source_;  // the bias as the source stores it
    // Whether the layout only transposes the source: one slot, tap 0, rows in order, K contiguous.
    bool transpose_only_ = false;
    float scale_ = 1.0f;  // an F8 source's
};

// Copies the dense matrix `source` into the dense `destination` of its shape, or of its transpose
// with `transpose`, converting BF16, F16 or F32 to F32 or F16 through a float rounded to nearest,
// or an F8 source with its `scale` to the F16 values a weight of it holds (ProductWeights), with
// the kernel ProductWeights gathers weights with. A barrier precedes it. Throws kinomtl::Error for
// views that are not dense GPU matrices of matching shapes.
void encode_weight_copy(const ProductKernels& kernels, runtime::CommandBuffer& commands,
                        const runtime::TensorView& source, const runtime::TensorView& destination,
                        bool transpose = false, float scale = 1.0f);

// How a linear map's FP16 weight is stored for the products: kn as [in][out]; nk as the
// checkpoint's [out][in], read transposed; nk_blocked as input_blocks [out][in / blocks] matrices
// of the weight's column blocks, each read transposed over one column block of the input's rows.
// The linear layer (layers/linear.hpp) chooses among them by shape.
enum class LinearLayout { kn, nk, nk_blocked };

// A linear map's prepared weight, for kernels that read it themselves: y = x W^T + b from `in` to
// `out` features, W in FP16 in `layout`, input block j's matrix at element offset block_offset(j)
// from address(), and the F32 bias at bias(), or 0 without one. It refers to the storage and the
// label of what made it, and lives no longer than they do.
struct LinearWeights {
    std::int64_t in = 0;
    std::int64_t out = 0;
    LinearLayout layout = LinearLayout::kn;
    int input_blocks = 1;
    const ProductWeights* storage = nullptr;
    std::string_view label;

    // Check the borrowed declaration against the prepared storage before a kernel uses it.
    void validate() const;
    std::uint64_t address() const noexcept { return storage->address(); }
    std::uint64_t bias() const noexcept { return storage->bias(); }
    std::uint32_t block_offset(std::size_t block) const { return storage->slot_offset(block); }
};

}  // namespace kinomtl::kernels
