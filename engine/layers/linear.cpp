#include "engine/layers/linear.hpp"

#include <limits>
#include <span>

#include "kinomtl/error.hpp"

namespace kinomtl::layers {

namespace {

using runtime::DType;
using runtime::TensorView;

constexpr Require require;

std::int64_t dim_or_zero(const TensorView& weight, int axis) {
    return weight.rank == 2 ? weight.dim(axis) : 0;
}

kernels::WeightLayout linear_layout(const TensorView& weight, const Linear::Options& options,
                                    const std::string& label) {
    require(weight.rank == 2 && weight.is_dense(),
            label + ": a linear weight is a dense [out, in], not " + weight.describe());
    const std::int64_t out = weight.dim(0), in = weight.dim(1);
    const int blocks = options.input_blocks;
    require(blocks >= 1 && in % blocks == 0, label + ": " + std::to_string(in) +
                                                 " inputs do not split into " +
                                                 std::to_string(blocks) + " blocks");
    require(blocks == 1 || options.layout == Linear::Layout::nk_blocked,
            label + ": only the nk_blocked layout splits its input");
    kernels::WeightLayout layout;
    switch (options.layout) {
        case Linear::Layout::kn:
            layout.depth = in;
            layout.columns = out;
            layout.stride_n = in;
            layout.stride_k = 1;
            layout.slot_taps = {0};
            break;
        case Linear::Layout::nk:
        case Linear::Layout::nk_blocked:
            // [out][in / blocks] per slot: row n is output feature n, column k input feature
            // j * in / blocks + k of slot j's block.
            layout.transposed = true;
            layout.depth = out;
            layout.columns = in / blocks;
            layout.stride_n = 1;
            layout.stride_k = in;
            layout.stride_j = in / blocks;
            for (int j = 0; j < blocks; ++j) {
                layout.slot_taps.push_back(j);
            }
            break;
    }
    return layout;
}

}  // namespace

Linear::Linear(runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const TensorView& weight,
               const TensorView* bias, const Options& options, std::string_view label, float scale)
    : label_(label),
      options_(options),
      in_(dim_or_zero(weight, 1)),
      out_(dim_or_zero(weight, 0)),
      weights_(gpu, kernels, weight, linear_layout(weight, options, std::string(label)),
               options.weights, bias, label, scale) {
    require(options.weights == DType::f16 || options.weights == DType::f32,
            label_ + ": a linear layer stores its weight in FP16 or F32");
    const std::int64_t blocks = options.input_blocks;
    const std::int64_t block = in_ / blocks;
    for (std::int64_t j = 0; j < blocks; ++j) {
        const std::int64_t b_offset = j * out_ * block;
        require(b_offset <= std::numeric_limits<std::uint32_t>::max(),
                label_ + ": a block of the weight lies past 32-bit offsets");
        taps_.push_back({static_cast<int>(j * block), static_cast<std::uint32_t>(b_offset)});
    }
}

void Linear::rebind(const TensorView& weight, const TensorView* bias, std::string_view label,
                    float scale) {
    require(weight.rank == 2 && weight.dim(0) == out_ && weight.dim(1) == in_,
            std::string(label) + ": the layer's weight is [" + std::to_string(out_) + ", " +
                std::to_string(in_) + "], not " + weight.describe());
    weights_.rebind(weight, bias, label, scale);
    label_ = label;
}

void Linear::encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                    const runtime::Signal& input, const runtime::Signal& output,
                    const LinearEpilogue& epilogue) const {
    const DType stored = weights_.dtype();
    require((input.dtype == DType::f16 || input.dtype == DType::f32) && input.channels == in_,
            label_ + ": the input must be F16 or F32 [rows, " + std::to_string(in_) + "], not " +
                input.describe());
    const kernels::product::Placement* placement = epilogue.placement;
    // The placed grid's tokens: whole frames of the input's grid, each placed frame
    // out_height x out_width, less a dropped one.
    std::int64_t placed_tokens = input.length;
    std::int64_t placed_channels = out_;
    if (placement != nullptr) {
        const std::int64_t plane = std::int64_t{placement->height} * placement->width;
        require(plane > 0 && input.length % plane == 0 && epilogue.residual == nullptr &&
                    epilogue.gate == 0,
                label_ +
                    ": a placed output takes whole frames of its grid, and no residual or "
                    "gate");
        placed_tokens = (input.length / plane * placement->stride_t - placement->drop_frames) *
                        placement->out_height * placement->out_width;
        placed_channels = placement->channels;
    }
    require((output.dtype == DType::f32 || (output.dtype == DType::f16 && stored == DType::f16)) &&
                output.channels == placed_channels && output.length == placed_tokens,
            label_ + ": the output must be " + (stored == DType::f16 ? "F16 or F32" : "F32") +
                " [" + std::to_string(placed_tokens) + ", " + std::to_string(placed_channels) +
                "], not " + output.describe());
    require(output.address != input.address, label_ + ": the output must not be the input");
    const runtime::Signal* residual = epilogue.residual;
    require(residual == nullptr || (residual->dtype == output.dtype && residual->channels == out_ &&
                                    residual->length == input.length),
            label_ + ": a residual must be laid out as the output");
    const kernels::product::Group group{0, static_cast<std::uint32_t>(taps_.size()), 0, 0};
    kernels::ProductCall call = product_call(input.dtype, output.dtype, epilogue);
    call.a = input.address;
    call.b = weights_.address();
    call.c = output.address;
    call.bias = weights_.bias();
    call.residual = residual != nullptr ? residual->address : 0;
    call.gate = epilogue.gate;
    call.rows = input.length;
    call.groups = std::span(&group, 1);
    call.taps = taps_;
    kernels::encode_product(kernels, commands, call);
}

const runtime::Pipeline& Linear::build_for(const kernels::ProductKernels& kernels,
                                           runtime::DType input, runtime::DType output,
                                           const LinearEpilogue& epilogue) const {
    return kernels::product_pipeline(kernels, product_call(input, output, epilogue));
}

const runtime::Pipeline& Linear::build_for(const kernels::ProductKernels& kernels, std::int64_t in,
                                           std::int64_t out, bool bias, const Options& options,
                                           runtime::DType input, runtime::DType output,
                                           const LinearEpilogue& epilogue) {
    return kernels::product_pipeline(
        kernels, product_call(in, out, bias, options, options.weights, input, output, epilogue));
}

kernels::ProductCall Linear::product_call(runtime::DType input, runtime::DType output,
                                          const LinearEpilogue& epilogue) const {
    return product_call(in_, out_, weights_.bias() != 0, options_, weights_.dtype(), input, output,
                        epilogue);
}

kernels::ProductCall Linear::product_call(std::int64_t in, std::int64_t out, bool bias,
                                          const Options& options, runtime::DType stored,
                                          runtime::DType input, runtime::DType output,
                                          const LinearEpilogue& epilogue) {
    kernels::ProductCall call;
    call.a_dtype = input;
    call.b_dtype = stored;
    call.c_dtype = output;
    call.columns = out;
    call.depth = in / options.input_blocks;
    call.a_row_stride = in;
    call.c_row_stride = out;
    call.placement = epilogue.placement;
    call.gate_row_stride = epilogue.gate_row_stride;
    call.transposed_b = options.layout != Layout::kn;
    call.fixed_widths = options.fixed_widths;
    call.epilogue = {.bias = bias,
                     .gelu = epilogue.gelu,
                     .silu = epilogue.silu,
                     .gate = epilogue.gate != 0,
                     .residuals = epilogue.residual != nullptr ? 1 : 0};
    return call;
}

}  // namespace kinomtl::layers
