#include "engine/adapters/fusion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "engine/kernels/product.h"
#include "kinomtl/error.hpp"

namespace kinomtl::adapters {

namespace {

constexpr Require require("adapter fusion: ");
using runtime::DType;
using runtime::TensorView;

void check_matrix(const TensorView& tensor) {
    require(tensor.rank == 2 && tensor.dim(0) > 0 && tensor.dim(1) > 0 && tensor.is_dense() &&
                tensor.address != 0,
            "a nonempty dense GPU matrix is required");
    require(tensor.numel() <= std::numeric_limits<std::uint32_t>::max(),
            "the matrix exceeds 32-bit kernel indexing");
}

bool floating(DType dtype) {
    return dtype == DType::bf16 || dtype == DType::f16 || dtype == DType::f32;
}

kernels::AdapterOutputLayout output_layout(const TensorView& base, const TensorView& output,
                                           const kernels::WeightLayout& layout) {
    const auto rows = base.dim(0), columns = base.dim(1);
    const auto slots = layout.slot_taps.size();
    require(slots > 0 && slots <= static_cast<std::size_t>(columns),
            "a prepared destination needs a bounded number of input blocks");
    const auto blocks = static_cast<std::int64_t>(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        require(layout.slot_taps[i] == static_cast<std::int64_t>(i),
                "a prepared destination needs ordered input blocks");
    }
    kernels::AdapterOutputLayout result;
    if (layout.transposed) {
        require(columns % blocks == 0 && layout.depth == rows &&
                    layout.columns == columns / blocks && layout.stride_n == 1 &&
                    layout.stride_k == columns &&
                    (blocks == 1 || layout.stride_j == columns / blocks),
                "the prepared NK layout must match the original weight");
        result.input_blocks = static_cast<unsigned int>(blocks);
    } else {
        require(blocks == 1 && layout.depth == columns && layout.columns == rows &&
                    layout.stride_n == columns && layout.stride_k == 1,
                "the prepared KN layout must match the original weight");
        result.transposed = true;
    }
    require(layout.input_order.empty() ||
                layout.input_order.size() == static_cast<std::size_t>(layout.depth),
            "the prepared layout must name every input row");
    for (std::size_t i = 0; i < layout.input_order.size(); ++i) {
        require(layout.input_order[i] == i, "a prepared linear layout needs identity row order");
    }
    check_matrix(output);
    require(output.dim(0) == blocks * layout.depth && output.dim(1) == layout.columns,
            "the prepared destination shape must match its layout");
    return result;
}

void gather_weight(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                   const TensorView& source, const TensorView& output,
                   const kernels::WeightLayout& layout) {
    namespace p = kernels::product;
    const p::WeightParams params{static_cast<std::uint32_t>(layout.depth),
                                 static_cast<std::uint32_t>(layout.columns),
                                 static_cast<std::uint32_t>(layout.slot_taps.size()),
                                 static_cast<std::uint32_t>(layout.stride_n),
                                 static_cast<std::uint32_t>(layout.stride_k),
                                 static_cast<std::uint32_t>(layout.stride_j),
                                 1.0f};
    commands.barrier();
    commands.bind(p::kWeightSource, source.address);
    commands.bind_array(p::kWeightTaps, std::span<const int>(layout.slot_taps));
    commands.bind_array(p::kWeightPermutation, std::span<const std::uint32_t>(layout.input_order));
    commands.bind(p::kWeightOutput, output.address);
    commands.bind_constant(p::kWeightParams, params);
    const std::uint32_t threads = std::min(params.columns, 64u);
    commands.dispatch(kernels.weights(source.dtype, output.dtype),
                      {(params.columns - 1) / threads + 1, params.depth, params.slots},
                      {threads, 1, 1});
}

}  // namespace

LoraFusion::LoraFusion(runtime::Gpu& gpu, const kernels::ProductKernels& products,
                       const kernels::AdapterFusion& kernel, const TensorView& base,
                       std::span<const LoraTerm> terms, DType destination,
                       LoraFusionOptions options, runtime::Buffer recycled_output, float base_scale)
    : LoraFusion(gpu, products, kernel, base, terms, destination, options,
                 std::move(recycled_output), {}, nullptr, base_scale) {}

LoraFusion::LoraFusion(runtime::Gpu& gpu, const kernels::ProductKernels& products,
                       const kernels::AdapterFusion& kernel, const TensorView& base,
                       std::span<const LoraTerm> terms, const TensorView& destination,
                       const kernels::WeightLayout& layout, LoraFusionOptions options,
                       float base_scale)
    : LoraFusion(gpu, products, kernel, base, terms, destination.dtype, options, {}, destination,
                 &layout, base_scale) {}

LoraFusion::LoraFusion(runtime::Gpu& gpu, const kernels::ProductKernels& products,
                       const kernels::AdapterFusion& kernel, const TensorView& base,
                       std::span<const LoraTerm> terms, DType destination,
                       LoraFusionOptions options, runtime::Buffer recycled_output,
                       const TensorView& external, const kernels::WeightLayout* layout,
                       float base_scale)
    : products_(products),
      kernel_(kernel),
      base_(base),
      base_scale_(base_scale),
      destination_(destination),
      options_(options) {
    const bool transposed = options.transposed;
    check_matrix(base);
    const bool f8 = base.dtype == DType::f8_e4m3 || base.dtype == DType::f8_e5m2;
    require(f8 || base.dtype == DType::bf16 || base.dtype == DType::f16 || base.dtype == DType::f32,
            "the base must be BF16, F16, F32 or F8");
    require(f8 || base_scale == 1.0f, "only an F8 base has a scale");
    require(destination == DType::f32 || destination == DType::f16,
            "the destination must be F32 or F16");
    const std::int64_t outputs = base.dim(transposed ? 1 : 0);
    const std::int64_t inputs = base.dim(transposed ? 0 : 1);
    for (const LoraTerm& term : terms) {
        require(std::isfinite(term.scale), "effective scale must be finite");
        if (term.scale == 0.0f) {
            continue;
        }
        check_matrix(term.down);
        check_matrix(term.up);
        require(floating(term.down.dtype) && floating(term.up.dtype),
                "factors must be BF16, F16 or F32");
        require(term.down.dim(1) == inputs && term.up.dim(0) == outputs &&
                    term.down.dim(0) == term.up.dim(1),
                "factor shapes do not match the logical weight");
        terms_.push_back(term);
    }
    const auto count = static_cast<std::size_t>(base.numel());
    const auto bytes = count * runtime::dtype_size(destination);
    if (layout != nullptr) {
        require(!transposed, "a prepared layout needs an original [out, in] base");
        output_layout_ = output_layout(base, external, *layout);
        output_ = external;
        external_ = true;
    } else if (recycled_output.valid()) {
        require(recycled_output.size() == std::max<std::size_t>(bytes, 16),
                "a recycled output must match the destination's allocation size");
        result_ = std::move(recycled_output);
    } else {
        result_ = runtime::shared_buffer(gpu, bytes, runtime::Residency::weights, "adapter weight");
    }
    if (result_.valid()) output_ = runtime::view(result_, destination, {base.dim(0), base.dim(1)});
    require(output_.address % runtime::dtype_size(destination) == 0,
            "the output must have scalar alignment");
    const auto overlaps = [&](const TensorView& input) {
        return output_.address >= input.address ? output_.address - input.address < input.nbytes()
                                                : input.address - output_.address < bytes;
    };
    require(!overlaps(base), "an output must not overlap its base");
    for (const auto& term : terms_) {
        require(!overlaps(term.down) && !overlaps(term.up),
                "an output must not overlap its factors");
    }
    if (options.check_finite && !terms_.empty()) {
        failure_ = runtime::shared_buffer(gpu, sizeof(std::uint32_t),
                                          runtime::Residency::activations, "adapter check");
        failure_.bytes().store<std::uint32_t>(0, 0);
    }
    single_pass_ = kernels::AdapterFusion::supports(terms_);
    if (single_pass_) return;
    if (layout != nullptr) {
        gather_layout_ = *layout;
        if (gather_layout_->input_order.empty()) {
            gather_layout_->input_order.resize(static_cast<std::size_t>(layout->depth));
            std::iota(gather_layout_->input_order.begin(), gather_layout_->input_order.end(), 0u);
        }
    }
    if (transposed || destination != DType::f32 || layout != nullptr) {
        working_ = runtime::shared_buffer(gpu, count * sizeof(float), runtime::Residency::weights,
                                          "adapter accumulation");
    }
    // Unusual ranks and long stacks retain the general product path. Conversion stays on the
    // GPU, and all intermediates belong to this prepared weight until its commands complete.
    for (auto& term : terms_) {
        for (TensorView* factor : {&term.down, &term.up}) {
            if (factor->dtype == DType::f32) continue;
            converted_.push_back(runtime::shared_buffer(
                gpu, static_cast<std::size_t>(factor->numel()) * sizeof(float),
                runtime::Residency::weights, "adapter widened factor"));
            const auto widened =
                runtime::view(converted_.back(), DType::f32, {factor->dim(0), factor->dim(1)});
            conversions_.emplace_back(*factor, widened);
            *factor = widened;
        }
        gates_.push_back(runtime::shared_buffer(gpu,
                                                static_cast<std::size_t>(inputs) * sizeof(float),
                                                runtime::Residency::weights, "adapter scale"));
        const std::vector<float> scale(static_cast<std::size_t>(inputs), term.scale);
        gates_.back().bytes().copy_from(std::as_bytes(std::span(scale)));
    }
}

TensorView LoraFusion::view() const {
    return external_ ? output_ : runtime::view(result_, destination_, {base_.dim(0), base_.dim(1)});
}

void LoraFusion::build_pipeline() const {
    if (single_pass_) {
        kernel_.build_for(base_, terms_, view(), options_.transposed, failure_.gpu_address() != 0,
                          output_layout_);
    }
}

void LoraFusion::encode(runtime::CommandBuffer& commands) const {
    if (single_pass_) {
        kernel_.encode(commands, base_, terms_, view(), options_.transposed, failure_.gpu_address(),
                       output_layout_, base_scale_);
        return;
    }
    for (const auto& [source, widened] : conversions_) {
        kernels::encode_weight_copy(products_, commands, source, widened, false);
    }
    const auto outputs = base_.dim(options_.transposed ? 1 : 0);
    const auto inputs = base_.dim(options_.transposed ? 0 : 1);
    const auto logical =
        runtime::view(working_.valid() ? working_ : result_, DType::f32, {outputs, inputs});
    kernels::encode_weight_copy(products_, commands, base_, logical, options_.transposed,
                                base_scale_);
    const std::array<kernels::product::Tap, 1> taps{{{0, 0}}};
    const std::array<kernels::product::Group, 1> groups{{{0, 1, 0, 0}}};
    for (std::size_t i = 0; i < terms_.size(); ++i) {
        const auto& term = terms_[i];
        // The gate precedes the residual in this product's epilogue: scale * (B @ A) + W.
        kernels::encode_product(products_, commands,
                                {.a = term.up.address,
                                 .b = term.down.address,
                                 .c = logical.address,
                                 .residual = logical.address,
                                 .gate = gates_[i].gpu_address(),
                                 .rows = outputs,
                                 .columns = inputs,
                                 .depth = term.down.dim(0),
                                 .a_row_stride = term.down.dim(0),
                                 .c_row_stride = inputs,
                                 .groups = groups,
                                 .taps = taps,
                                 .epilogue = {.gate = true, .residuals = 1}});
    }
    if (gather_layout_) {
        gather_weight(products_, commands, logical, view(), *gather_layout_);
    } else if (working_.valid()) {
        kernels::encode_weight_copy(products_, commands, logical, view(), options_.transposed);
    }
    if (failure_.valid()) kernel_.encode_check(commands, view(), failure_.gpu_address());
}

void LoraFusion::release_scratch() noexcept {
    working_ = runtime::Buffer{};
    converted_.clear();
}

void LoraFusion::check() const {
    if (failure_.valid()) {
        require(failure_.bytes().load<std::uint32_t>(0) == 0,
                "the fused weight is not finite in its destination dtype");
    }
}

runtime::Buffer fuse_lora(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                          const kernels::AdapterFusion& fusion, const TensorView& base,
                          std::span<const LoraTerm> terms, DType destination,
                          LoraFusionOptions options, float base_scale) {
    LoraFusion prepared(gpu, kernels, fusion, base, terms, destination, options, {}, base_scale);
    auto commands = gpu.begin("adapter fusion");
    prepared.encode(commands);
    gpu.wait(gpu.commit(commands));
    prepared.check();
    return prepared.take_result();
}

}  // namespace kinomtl::adapters
