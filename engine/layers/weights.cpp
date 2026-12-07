#include "engine/layers/weights.hpp"

#include <cstddef>
#include <optional>
#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::layers {

namespace {

using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;

constexpr Require require;

}  // namespace

TensorView float_tensor(const runtime::TensorSource& source, const std::string& name,
                        std::initializer_list<std::int64_t> shape) {
    const TensorView view = source.view(name);
    require(view.dtype == DType::bf16 || view.dtype == DType::f16 || view.dtype == DType::f32,
            name + " must be BF16, F16 or F32, not " + view.describe());
    bool matches = view.rank == static_cast<int>(shape.size());
    int axis = 0;
    for (const std::int64_t extent : shape) {
        matches = matches && view.dim(axis++) == extent;
    }
    require(matches, name + " must be " + runtime::shape_text(shape) + ", not " + view.describe());
    return view;
}

namespace {

// The linear layer `name`'s weight from `source`, checked to be [out, in]: an F8 one as the source
// leaves it with its scale, any other as float_tensor reads it.
runtime::ScaledTensor linear_weight(const runtime::TensorSource& source, const std::string& name,
                                    std::int64_t out, std::int64_t in) {
    const std::string key = name + ".weight";
    if (std::optional<runtime::ScaledTensor> f8 = source.scaled(key)) {
        const std::int64_t shape[] = {out, in};
        require(f8->values.rank == 2 && f8->values.dim(0) == out && f8->values.dim(1) == in,
                key + " must be " + runtime::shape_text(shape) + ", not " + f8->values.describe());
        return *f8;
    }
    return {float_tensor(source, key, {out, in}), 1.0f};
}

}  // namespace

Linear load_linear(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                   const runtime::TensorSource& source, const std::string& name, std::int64_t out,
                   std::int64_t in, bool bias, const Linear::Options& options) {
    const runtime::ScaledTensor weight = linear_weight(source, name, out, in);
    if (!bias) {
        return Linear(gpu, kernels, weight.values, nullptr, options, name, weight.scale);
    }
    const TensorView bias_view = float_tensor(source, name + ".bias", {out});
    return Linear(gpu, kernels, weight.values, &bias_view, options, name, weight.scale);
}

void encode_stacked_rows(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                         std::span<const TensorView> parts, const TensorView& destination) {
    require(destination.rank == 2 && destination.is_dense() &&
                (destination.dtype == DType::f16 || destination.dtype == DType::f32),
            "stacked weights go to a dense F16 or F32 [rows, in], not " + destination.describe());
    std::int64_t rows = 0;
    for (const TensorView& part : parts) {
        require(part.rank == 2 && part.dim(1) == destination.dim(1),
                "a stacked weight must be [rows, " + std::to_string(destination.dim(1)) +
                    "], not " + part.describe());
        rows += part.dim(0);
    }
    require(!parts.empty() && rows == destination.dim(0),
            "the stacked weights' " + std::to_string(rows) + " rows must fill " +
                destination.describe());
    const std::size_t row_bytes =
        static_cast<std::size_t>(destination.dim(1)) * runtime::dtype_size(destination.dtype);
    std::size_t offset = 0;
    for (const TensorView& part : parts) {
        const std::int64_t shape[] = {part.dim(0), destination.dim(1)};
        const std::size_t bytes = static_cast<std::size_t>(part.dim(0)) * row_bytes;
        // A GPU-only destination has no CPU view to narrow.
        const runtime::HostBytes host = destination.host.size() == 0
                                            ? destination.host
                                            : destination.host.subspan(offset, bytes);
        kernels::encode_weight_copy(
            kernels, commands, part,
            TensorView::dense(destination.dtype, shape, destination.address + offset, host));
        offset += bytes;
    }
}

void reload_linear(Linear& linear, const runtime::TensorSource& source, const std::string& name) {
    const runtime::ScaledTensor weight =
        linear_weight(source, name, linear.out_features(), linear.in_features());
    if (!linear.has_bias()) {
        linear.rebind(weight.values, nullptr, name, weight.scale);
        return;
    }
    const TensorView bias = float_tensor(source, name + ".bias", {linear.out_features()});
    linear.rebind(weight.values, &bias, name, weight.scale);
}

}  // namespace kinomtl::layers
