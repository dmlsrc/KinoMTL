#include "engine/layers/conv1d.hpp"

#include <algorithm>

#include "engine/kernels/counts.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::layers {

namespace {

using kernels::i32;
using kernels::u32;
namespace c1 = kernels::product;
using kernels::encode_product;
using kernels::ProductCall;
using kernels::ProductKernels;
using kernels::WeightLayout;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::Signal;
using runtime::TensorView;

constexpr Require require("conv1d: ");

}  // namespace

namespace {

WeightLayout conv_layout(const TensorView& weight, const Conv1d::Options& options) {
    require(weight.rank == 3, "a Conv1d weight is [COUT, CIN, k], not " + weight.describe());
    const std::int64_t out = weight.dim(0), in = weight.dim(1), k = weight.dim(2);
    WeightLayout layout;
    layout.depth = in;
    layout.columns = out;
    layout.stride_n = in * k;
    layout.stride_k = k;
    layout.stride_j = 1;
    for (std::int64_t j = 0; j < k; ++j) {
        layout.slot_taps.push_back(static_cast<int>(j));
    }
    layout.input_order = options.input_order;
    return layout;
}

WeightLayout transpose_layout(const TensorView& weight, int stride, int padding,
                              std::vector<c1::Group>& groups, std::vector<c1::Tap>& taps,
                              int& reach) {
    require(weight.rank == 3,
            "a ConvTranspose1d weight is [CIN, COUT, k], not " + weight.describe());
    const std::int64_t in = weight.dim(0), out = weight.dim(1), k = weight.dim(2);
    require(stride >= 1 && padding >= 0 && k - 2 * padding == stride,
            "a transposed convolution of length " + std::to_string(k) + ", stride " +
                std::to_string(stride) + " and padding " + std::to_string(padding) +
                " does not make stride rows per input row");
    WeightLayout layout;
    layout.depth = in;
    layout.columns = out;
    layout.stride_n = k;
    layout.stride_k = out * k;
    layout.stride_j = 1;
    reach = 0;
    // Phase r of output row u s + r: taps j = m s + r + p in [0, k), reading input row u - m.
    for (int r = 0; r < stride; ++r) {
        c1::Group group{static_cast<std::uint32_t>(taps.size()), 0,
                        static_cast<std::uint32_t>(r * out), 0};
        for (std::int64_t m = -k; m <= k; ++m) {
            const std::int64_t j = m * stride + r + padding;
            if (j < 0 || j >= k) {
                continue;
            }
            const auto slot = static_cast<std::int64_t>(layout.slot_taps.size());
            layout.slot_taps.push_back(static_cast<int>(j));
            taps.push_back({i32(-m * in, "a tap's row offset"),
                            u32(slot * in * out, "a tap's matrix offset")});
            ++group.taps;
            reach = std::max(reach, static_cast<int>(m < 0 ? -m : m));
        }
        groups.push_back(group);
    }
    return layout;
}

void check_output(const std::string& label, const Signal& input, const LayerOutput& out,
                  std::int64_t rows, int in_channels, std::int64_t channels, int reach) {
    require(input.channels == in_channels, label + ": an input of " +
                                               std::to_string(input.channels) + " channels, not " +
                                               std::to_string(in_channels));
    require(input.address != 0 && input.guard >= reach, label + ": the input " + input.describe() +
                                                            " needs " + std::to_string(reach) +
                                                            " guard rows");
    require(out.output.address != 0 && out.output.length == rows && out.output.channels == channels,
            label + ": the output must be [" + std::to_string(rows) + ", " +
                std::to_string(channels) + "], not " + out.output.describe());
    require(out.output.address != input.address, label + ": the output cannot be the input");
    for (const Signal* residual : {out.residual, out.residual2}) {
        require(
            residual == nullptr || (residual->length == rows && residual->channels == channels &&
                                    residual->dtype == out.output.dtype),
            label + ": a residual must match the output " + out.output.describe());
    }
    require(out.residual != nullptr || out.residual2 == nullptr,
            label + ": a second residual needs a first");
}

// A layer's product of `input` by `weights` into `out`: the types and addresses, the bias and
// residuals, rows, columns, the input's row stride, the scale and the epilogue. The caller sets
// the depth, the output's row stride, the groups and the taps.
// What chooses a layer call's pipeline: the types, the bias and the epilogue (its widths are read
// at run time).
ProductCall kinds_call(DType input, DType stored, bool bias, const LayerOutput& out) {
    ProductCall call;
    call.a_dtype = input;
    call.b_dtype = stored;
    call.c_dtype = out.output.dtype;
    call.epilogue = {.bias = bias,
                     .residuals = out.residual2 != nullptr ? 2 : (out.residual != nullptr ? 1 : 0),
                     .scale = out.scale.has_value(),
                     .clip = out.clip};
    return call;
}

ProductCall layer_call(const Signal& input, const kernels::ProductWeights& weights,
                       const LayerOutput& out, int in_channels, int out_channels) {
    ProductCall call = kinds_call(input.dtype, weights.dtype(), weights.bias() != 0, out);
    call.a = input.address;
    call.b = weights.address();
    call.c = out.output.address;
    call.bias = weights.bias();
    call.residual = out.residual != nullptr ? out.residual->address : 0;
    call.residual2 = out.residual2 != nullptr ? out.residual2->address : 0;
    call.rows = input.length;
    call.columns = out_channels;
    call.a_row_stride = in_channels;
    call.scale = out.scale.value_or(1.0f);
    return call;
}

}  // namespace

Conv1d::Conv1d(runtime::Gpu& gpu, const ProductKernels& kernels, const TensorView& weight,
               const TensorView* bias, const Options& options, std::string_view label)
    : options_(options),
      label_(label),
      in_channels_(weight.rank == 3 ? static_cast<int>(weight.dim(1)) : 0),
      out_channels_(weight.rank == 3 ? static_cast<int>(weight.dim(0)) : 0),
      kernel_size_(weight.rank == 3 ? static_cast<int>(weight.dim(2)) : 0),
      weights_(gpu, kernels, weight, conv_layout(weight, options), options.weight_dtype, bias,
               label) {
    require(kernel_size_ % 2 == 1 && options.dilation >= 1,
            label_ + ": a convolution needs an odd length and a positive dilation");
    const int half = (kernel_size_ - 1) / 2;
    for (int j = 0; j < kernel_size_; ++j) {
        taps_.push_back({i32(static_cast<std::int64_t>(j - half) * options.dilation * in_channels_,
                             label_ + "'s tap offset"),
                         weights_.slot_offset(static_cast<std::size_t>(j))});
    }
}

void Conv1d::encode(const ProductKernels& kernels, CommandBuffer& commands, const Signal& input,
                    const LayerOutput& out) const {
    check_output(label_, input, out, input.length, in_channels_, out_channels_, reach());
    // Joined, the one tap starts at the first tap's row and spans every tap's matrix, which the
    // weight's slots hold one after another.
    const bool joined = options_.join_taps && options_.dilation == 1 && kernel_size_ > 1;
    const c1::Group group{0, joined ? 1u : static_cast<std::uint32_t>(taps_.size()), 0, 0};
    ProductCall call = layer_call(input, weights_, out, in_channels_, out_channels_);
    call.depth = joined ? static_cast<std::int64_t>(kernel_size_) * in_channels_ : in_channels_;
    call.c_row_stride = out_channels_;
    call.groups = std::span(&group, 1);
    call.taps = joined ? std::span<const c1::Tap>(taps_).first(1) : std::span<const c1::Tap>(taps_);
    encode_product(kernels, commands, call);
}

const runtime::Pipeline& Conv1d::build_for(const ProductKernels& kernels, DType input,
                                           const LayerOutput& out) const {
    return build_for(kernels, weights_.dtype(), weights_.bias() != 0, input, out);
}

const runtime::Pipeline& Conv1d::build_for(const ProductKernels& kernels, DType weights, bool bias,
                                           DType input, const LayerOutput& out) {
    return kernels::product_pipeline(kernels, kinds_call(input, weights, bias, out));
}

ConvTranspose1d::ConvTranspose1d(runtime::Gpu& gpu, const ProductKernels& kernels,
                                 const TensorView& weight, const TensorView* bias, int stride,
                                 int padding, DType weight_dtype, std::string_view label)
    : label_(label),
      in_channels_(weight.rank == 3 ? static_cast<int>(weight.dim(0)) : 0),
      out_channels_(weight.rank == 3 ? static_cast<int>(weight.dim(1)) : 0),
      stride_(stride),
      weights_(gpu, kernels, weight,
               transpose_layout(weight, stride, padding, groups_, taps_, reach_), weight_dtype,
               bias, label) {}

void ConvTranspose1d::encode(const ProductKernels& kernels, CommandBuffer& commands,
                             const Signal& input, const LayerOutput& out) const {
    check_output(label_, input, out, input.length * stride_, in_channels_, out_channels_, reach_);
    ProductCall call = layer_call(input, weights_, out, in_channels_, out_channels_);
    call.depth = in_channels_;
    call.c_row_stride = static_cast<std::int64_t>(stride_) * out_channels_;
    call.groups = groups_;
    call.taps = taps_;
    encode_product(kernels, commands, call);
}

const runtime::Pipeline& ConvTranspose1d::build_for(const ProductKernels& kernels, DType input,
                                                    const LayerOutput& out) const {
    // Its phases run one grouped product of the convolutions' kind.
    return Conv1d::build_for(kernels, weights_.dtype(), weights_.bias() != 0, input, out);
}

}  // namespace kinomtl::layers
