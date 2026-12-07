// 1D convolutions on the product kernels (engine/kernels/product.hpp): PyTorch's Conv1d and
// ConvTranspose1d over time-major Signals (runtime/tensor.hpp), whose guard rows of zeros the
// convolutions read as their padding.
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.h"
#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::layers {

// Where a layer writes and what its epilogue adds: residual signals of the output's shape, a
// factor, and a clamp of finite values to [-1, 1].
struct LayerOutput {
    runtime::Signal output;
    const runtime::Signal* residual = nullptr;
    const runtime::Signal* residual2 = nullptr;
    std::optional<float> scale;
    bool clip = false;
};

// A 1D convolution of odd length k, stride 1, zero padding (k - 1) / 2 * dilation on each side, so
// the output has the input's rows: PyTorch's Conv1d with that padding, its weight [COUT, CIN, k]
// as the checkpoint stores it.
class Conv1d {
   public:
    struct Options {
        int dilation = 1;
        runtime::DType weight_dtype = runtime::DType::f32;
        // The source input channel of each of the input's columns, when the input holds them in
        // another order (empty: the same order).
        std::vector<std::uint32_t> input_order;
        // Undilated, the k taps' rows of an output row are k consecutive rows of the input, one
        // span of k CIN values: run them as one product of depth k CIN over overlapping rows
        // instead of k products of depth CIN.
        bool join_taps = true;
    };

    // `weight` is [COUT, CIN, k], BF16, F16 or F32 on the GPU; `bias` is [COUT] or null.
    Conv1d(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
           const runtime::TensorView& weight, const runtime::TensorView* bias,
           const Options& options, std::string_view label);

    void prepare(runtime::CommandBuffer& commands) const { weights_.prepare(commands); }

    int in_channels() const noexcept { return in_channels_; }
    int out_channels() const noexcept { return out_channels_; }
    int kernel_size() const noexcept { return kernel_size_; }
    // The rows the convolution reads beyond each end of its input, which its guards must hold.
    int reach() const noexcept { return (kernel_size_ - 1) / 2 * options_.dilation; }
    std::size_t weight_bytes() const noexcept { return weights_.bytes(); }
    bool has_bias() const noexcept { return weights_.bias() != 0; }
    const std::string& label() const noexcept { return label_; }

    // Encodes the convolution of `input` into `out.output`, which has the input's rows and
    // out_channels() channels. The output may be a residual (an accumulation in place) but not the
    // input.
    void encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                const runtime::Signal& input, const LayerOutput& out) const;
    // Builds the product pipeline encode() runs for `input` rows of that type into `out`, whose
    // output's type and epilogue kinds alone choose it (its addresses unread), so a later encode
    // finds it built; from any thread (runtime::run_concurrently).
    const runtime::Pipeline& build_for(const kernels::ProductKernels& kernels, runtime::DType input,
                                       const LayerOutput& out) const;
    // The same before a layer is made: its weights' stored type and whether it has a bias choose
    // it with the call's; a ConvTranspose1d's call of those kinds runs the same pipeline.
    static const runtime::Pipeline& build_for(const kernels::ProductKernels& kernels,
                                              runtime::DType weights, bool bias,
                                              runtime::DType input, const LayerOutput& out);

   private:
    Options options_;
    std::string label_;
    int in_channels_ = 0;
    int out_channels_ = 0;
    int kernel_size_ = 0;
    kernels::ProductWeights weights_;
    std::vector<kernels::product::Tap> taps_;
};

// A transposed 1D convolution with kernel length k, stride s and padding p where k - 2p = s, so
// each input row becomes s output rows: PyTorch's ConvTranspose1d, its weight [CIN, COUT, k] as
// the checkpoint stores it. It runs as s phase convolutions: output row u s + r sums input rows
// u - m against taps m s + r + p, each phase's columns written s rows apart.
class ConvTranspose1d {
   public:
    // `weight` is [CIN, COUT, k], BF16, F16 or F32 on the GPU; `bias` is [COUT] or null.
    ConvTranspose1d(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                    const runtime::TensorView& weight, const runtime::TensorView* bias, int stride,
                    int padding, runtime::DType weight_dtype, std::string_view label);

    void prepare(runtime::CommandBuffer& commands) const { weights_.prepare(commands); }

    int in_channels() const noexcept { return in_channels_; }
    int out_channels() const noexcept { return out_channels_; }
    int stride() const noexcept { return stride_; }
    int reach() const noexcept { return reach_; }
    std::size_t weight_bytes() const noexcept { return weights_.bytes(); }
    bool has_bias() const noexcept { return weights_.bias() != 0; }
    const std::string& label() const noexcept { return label_; }

    // Encodes the transposed convolution of `input` into `out.output`, which has stride() times
    // the input's rows and out_channels() channels.
    void encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                const runtime::Signal& input, const LayerOutput& out) const;
    // Builds the product pipeline encode() runs for `input` rows of that type into `out`, whose
    // output's type and epilogue kinds alone choose it (its addresses unread), so a later encode
    // finds it built; from any thread (runtime::run_concurrently).
    const runtime::Pipeline& build_for(const kernels::ProductKernels& kernels, runtime::DType input,
                                       const LayerOutput& out) const;

   private:
    std::string label_;
    int in_channels_ = 0;
    int out_channels_ = 0;
    int stride_ = 0;
    // Filled by the weights' layout as weights_ is made, so declared before it.
    int reach_ = 0;
    std::vector<kernels::product::Group> groups_;
    std::vector<kernels::product::Tap> taps_;
    kernels::ProductWeights weights_;
};

}  // namespace kinomtl::layers
