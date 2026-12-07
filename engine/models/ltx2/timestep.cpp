#include "engine/models/ltx2/timestep.hpp"

#include <cmath>
#include <string>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::DType;
using runtime::Signal;

constexpr Require require("AdaLN: ");

void write_features(float t, runtime::HostBytes out) {
    const auto count = out.size() / sizeof(_Float16);
    require(out.size() % sizeof(_Float16) == 0 && count > 0 && count % 2 == 0,
            "the sinusoid needs an even, positive feature count, not " + std::to_string(count));
    const std::size_t half = count / 2;
    // LTX's reference rounds -ln(10000) to FP32, then multiplies and divides in FP32. Large
    // timesteps make large arguments, so the cosine and sine of the FP32 argument are taken in
    // double and rounded once.
    const auto scale = static_cast<float>(-std::log(10000.0));
    for (std::size_t i = 0; i < half; ++i) {
        const float exponent = scale * static_cast<float>(i) / static_cast<float>(half);
        const float argument = t * std::exp(exponent);
        out.store<_Float16>(i, static_cast<_Float16>(std::cos(static_cast<double>(argument))));
        out.store<_Float16>(half + i,
                            static_cast<_Float16>(std::sin(static_cast<double>(argument))));
    }
}

}  // namespace

void timestep_features(float t, std::span<_Float16> out) {
    write_features(t, runtime::HostBytes(std::as_writable_bytes(out)));
}

AdaLn::AdaLn(runtime::Gpu& gpu, const AdaLnWeights& weights, int max_rows)
    : weights_(&weights), max_rows_(max_rows) {
    require(max_rows > 0, "the path needs at least one row, not " + std::to_string(max_rows));
    const auto buffer = [&](std::int64_t channels, const char* label) {
        return gpu.new_buffer(Signal::bytes(DType::f16, max_rows, channels, 0),
                              runtime::Storage::shared, runtime::Residency::activations, label);
    };
    const std::int64_t embedding = weights.linear_2.out_features();
    sinusoid_ = buffer(weights.linear_1.in_features(), "AdaLN sinusoid");
    hidden_ = buffer(embedding, "AdaLN hidden");
    embedded_ = buffer(embedding, "AdaLN embedded");
    activated_ = buffer(embedding, "AdaLN activated");
    modulation_ = buffer(std::int64_t{weights.count} * weights.width, "AdaLN modulation");
}

void AdaLn::encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                   std::span<const float> timesteps) {
    require(!timesteps.empty() && timesteps.size() <= static_cast<std::size_t>(max_rows_),
            "the path runs 1 to " + std::to_string(max_rows_) + " timesteps, not " +
                std::to_string(timesteps.size()));
    const auto rows = static_cast<std::int64_t>(timesteps.size());
    const std::int64_t features = weights_->linear_1.in_features();
    const std::int64_t embedding = weights_->linear_2.out_features();
    for (std::int64_t r = 0; r < rows; ++r) {
        write_features(
            timesteps[static_cast<std::size_t>(r)],
            sinusoid_.bytes().subspan(static_cast<std::size_t>(r * features) * sizeof(_Float16),
                                      static_cast<std::size_t>(features) * sizeof(_Float16)));
    }
    const auto signal = [&](const runtime::Buffer& buffer, std::int64_t channels) {
        return Signal::in(buffer, DType::f16, rows, channels, 0);
    };
    const Signal hidden = signal(hidden_, embedding);
    weights_->linear_1.encode(kernels, commands, signal(sinusoid_, features), hidden,
                              {.silu = true});
    weights_->linear_2.encode(kernels, commands, hidden, signal(embedded_, embedding));
    const Signal activated = signal(activated_, embedding);
    weights_->linear_2.encode(kernels, commands, hidden, activated, {.silu = true});
    weights_->linear.encode(kernels, commands, activated,
                            signal(modulation_, std::int64_t{weights_->count} * weights_->width));
    rows_ = static_cast<int>(rows);
}

std::vector<std::function<void()>> AdaLn::pipeline_builds(const kernels::ProductKernels& kernels,
                                                          std::int64_t features,
                                                          std::int64_t embedding,
                                                          std::int64_t outputs) {
    // encode()'s products, in its order: the weights' layers have biases and the plain layout.
    const auto build = [&kernels](std::int64_t in, std::int64_t out, bool silu) {
        return [&kernels, in, out, silu] {
            (void)layers::Linear::build_for(kernels, in, out, true, {}, DType::f16, DType::f16,
                                            {.silu = silu});
        };
    };
    return {build(features, embedding, true), build(embedding, embedding, false),
            build(embedding, embedding, true), build(embedding, outputs, false)};
}

runtime::TensorView AdaLn::embedded() const {
    return runtime::view(embedded_, DType::f16, {rows_, weights_->linear_2.out_features()});
}

runtime::TensorView AdaLn::modulation() const {
    return runtime::view(modulation_, DType::f16, {rows_, weights_->count, weights_->width});
}

}  // namespace kinomtl::ltx2
