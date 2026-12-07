// GroupNorm, its residual and SiLU against exact results in double: the upscaler's 1024 channels
// in 32 groups, with and without the residual and SiLU, over pixel counts that are not whole
// chunks of the reduction; groups of 4 and of 64 channels, the reduction's smallest and a larger
// simdgroup share; values far from zero with a small spread, whose variance only survives FP32 when
// it is taken about the mean; and the output written over its input or over the residual. Each
// FP16 output lies within 0.5625 of its spacing of the exact value, plus what FP32 statistics and
// arithmetic allow before that rounding: 1e-6 of the terms it sums (the normalized value times
// gamma, beta, the residual), and one FP32 spacing of the group's mean, which the normalization
// scales by gamma / sigma.
#include "engine/kernels/group_norm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using test::upload;

// The spacing of FP16 values around v.
double half_spacing(double v) {
    const double magnitude = std::fabs(v);
    if (magnitude < 6.103515625e-05) {
        return 5.9604644775390625e-08;
    }
    return std::ldexp(1.0, std::ilogb(magnitude) - 10);
}

struct Case {
    const char* name;
    std::int64_t pixels;
    std::int64_t channels;
    int groups;
    float mean;
    float spread;
    bool residual;
    bool silu;
    enum class Out { separate, over_input, over_residual } out;
};

void check(runtime::Gpu& gpu, const kernels::GroupNormKernels& kernels, const Case& c,
           std::uint64_t seed) {
    const auto count = static_cast<std::size_t>(c.pixels * c.channels);
    const std::vector<_Float16> x = test::normal_f16(count, c.mean, c.spread, seed);
    const std::vector<_Float16> r = test::normal_f16(count, 0.0f, 1.0f, seed + 1);
    std::vector<float> gamma(static_cast<std::size_t>(c.channels));
    std::vector<float> beta(gamma.size());
    {
        const std::vector<_Float16> g = test::normal_f16(gamma.size(), 1.0f, 0.2f, seed + 2);
        const std::vector<_Float16> b = test::normal_f16(gamma.size(), 0.0f, 0.3f, seed + 3);
        for (std::size_t i = 0; i < gamma.size(); ++i) {
            gamma[i] = static_cast<float>(g[i]);
            beta[i] = static_cast<float>(b[i]);
        }
    }
    Buffer x_buffer = upload(gpu, x, "group norm x");
    Buffer r_buffer = upload(gpu, r, "group norm residual");
    Buffer gamma_buffer = upload(gpu, gamma, "group norm gamma");
    Buffer beta_buffer = upload(gpu, beta, "group norm beta");
    Buffer out_buffer =
        gpu.new_buffer(count * 2, Storage::shared, Residency::activations, "group norm out");
    std::ranges::fill(out_buffer.bytes().write(), std::byte{0xff});
    kernels::GroupNormScratch scratch{
        gpu.new_buffer(kernels::GroupNormKernels::partials_bytes(c.pixels, c.groups),
                       Storage::shared, Residency::activations, "group norm partials"),
        gpu.new_buffer(kernels::GroupNormKernels::statistics_bytes(c.groups), Storage::shared,
                       Residency::activations, "group norm statistics")};
    const Buffer& destination = c.out == Case::Out::over_input      ? x_buffer
                                : c.out == Case::Out::over_residual ? r_buffer
                                                                    : out_buffer;
    const runtime::TensorView residual_view =
        runtime::view(r_buffer, DType::f16, {c.pixels, c.channels});
    runtime::CommandBuffer commands = gpu.begin(std::string("group norm test: ") + c.name);
    kernels.encode(commands, runtime::view(x_buffer, DType::f16, {c.pixels, c.channels}), c.groups,
                   runtime::view(gamma_buffer, DType::f32, {c.channels}),
                   runtime::view(beta_buffer, DType::f32, {c.channels}), 1e-5f,
                   c.residual ? &residual_view : nullptr, c.silu,
                   runtime::view(destination, DType::f16, {c.pixels, c.channels}), scratch);
    gpu.wait(gpu.commit(commands));

    const std::int64_t group_channels = c.channels / c.groups;
    std::vector<double> mean(static_cast<std::size_t>(c.groups), 0.0);
    std::vector<double> inverse(mean.size(), 0.0);
    for (int g = 0; g < c.groups; ++g) {
        double sum = 0.0;
        for (std::int64_t p = 0; p < c.pixels; ++p) {
            for (std::int64_t k = 0; k < group_channels; ++k) {
                sum += static_cast<double>(
                    x[static_cast<std::size_t>(p * c.channels + g * group_channels + k)]);
            }
        }
        const double n = static_cast<double>(c.pixels * group_channels);
        const double m = sum / n;
        double squares = 0.0;
        for (std::int64_t p = 0; p < c.pixels; ++p) {
            for (std::int64_t k = 0; k < group_channels; ++k) {
                const double d =
                    static_cast<double>(
                        x[static_cast<std::size_t>(p * c.channels + g * group_channels + k)]) -
                    m;
                squares += d * d;
            }
        }
        mean[static_cast<std::size_t>(g)] = m;
        inverse[static_cast<std::size_t>(g)] = 1.0 / std::sqrt(squares / n + 1e-5);
    }
    const auto out = destination.bytes().values<_Float16>();
    double worst = 0.0;
    std::size_t worst_index = 0;
    bool finite = true;
    for (std::size_t i = 0; i < count; ++i) {
        const auto channel = static_cast<std::size_t>(static_cast<std::int64_t>(i) % c.channels);
        const auto g = channel / static_cast<std::size_t>(group_channels);
        double y =
            (static_cast<double>(x[i]) - mean[g]) * inverse[g] * gamma[channel] + beta[channel];
        if (c.residual) {
            y += static_cast<double>(r[i]);
        }
        if (c.silu) {
            y = y / (1.0 + std::exp(-y));
        }
        const double value = static_cast<double>(out[i]);
        finite = finite && std::isfinite(value);
        const double scaled = std::fabs(gamma[channel]) * inverse[g];
        const double terms = std::fabs(static_cast<double>(x[i]) - mean[g]) * scaled +
                             std::fabs(beta[channel]) +
                             (c.residual ? std::fabs(static_cast<double>(r[i])) : 0.0);
        const double mean_spacing =
            mean[g] == 0.0 ? 0.0 : std::ldexp(1.0, std::ilogb(std::fabs(mean[g])) - 23);
        const double excess = std::fabs(value - y) /
                              (0.5625 * half_spacing(y) + 1e-6 * terms + mean_spacing * scaled);
        if (!(excess <= worst)) {
            worst = excess;
            worst_index = i;
        }
    }
    KINOMTL_EXPECT(finite && worst <= 1.0,
                   std::string(c.name) + ": output " + std::to_string(worst_index) + " is " +
                       std::to_string(static_cast<double>(out[worst_index])) + ", " +
                       std::to_string(worst) + " times the bound from exact");
}

void check_refusals(runtime::Gpu& gpu, const kernels::GroupNormKernels& kernels) {
    Buffer x = gpu.new_buffer(4096, Storage::shared, Residency::activations, "refusal x");
    Buffer affine = gpu.new_buffer(4096, Storage::shared, Residency::activations, "refusal affine");
    kernels::GroupNormScratch scratch{
        gpu.new_buffer(4096, Storage::shared, Residency::activations, "refusal partials"),
        gpu.new_buffer(4096, Storage::shared, Residency::activations, "refusal statistics")};
    int refused = 0;
    const auto attempt = [&](std::int64_t channels, int groups) {
        runtime::CommandBuffer commands = gpu.begin("group norm refusal");
        try {
            kernels.encode(commands, runtime::view(x, DType::f16, {4, channels}), groups,
                           runtime::view(affine, DType::f32, {channels}),
                           runtime::view(affine, DType::f32, {channels}), 1e-5f, nullptr, true,
                           runtime::view(x, DType::f16, {4, channels}), scratch);
        } catch (const Error&) {
            ++refused;
        }
    };
    attempt(96, 4);   // groups of 24 channels: 6 threads, not a power of two
    attempt(64, 3);   // 64 channels do not split into 3 groups
    attempt(512, 2);  // groups of 256 channels: 64 threads, more than a simdgroup
    KINOMTL_EXPECT(refused == 3, "groups the reduction cannot hold are refused, " +
                                     std::to_string(refused) + " of 3");
}

void check_storage_refusals(runtime::Gpu& gpu, const kernels::GroupNormKernels& kernels) {
    Buffer storage = gpu.new_buffer(4096, Storage::shared, Residency::activations,
                                    "group norm alignment storage");
    struct Streams {
        runtime::TensorView input, output, residual, gamma, beta;
    };
    const Streams valid{runtime::view(storage, DType::f16, {4, 64}, 8),
                        runtime::view(storage, DType::f16, {4, 64}, 1032),
                        runtime::view(storage, DType::f16, {4, 64}, 2056),
                        runtime::view(storage, DType::f32, {64}, 3072),
                        runtime::view(storage, DType::f32, {64}, 3328)};
    const auto partial_bytes = kernels::GroupNormKernels::partials_bytes(4, 2);
    const auto statistic_bytes = kernels::GroupNormKernels::statistics_bytes(2);
    const kernels::GroupNormScratch scratch{
        gpu.new_buffer(partial_bytes, Storage::shared, Residency::activations, "norm partials"),
        gpu.new_buffer(statistic_bytes, Storage::shared, Residency::activations,
                       "norm statistics")};
    const auto refused = [&](const Streams& views, const kernels::GroupNormScratch& area) {
        // Never submit this buffer, including if a missing guard admits an invalid view.
        runtime::CommandBuffer commands = gpu.begin("group norm storage refusal");
        try {
            kernels.encode(commands, views.input, 2, views.gamma, views.beta, 1e-5f,
                           &views.residual, true, views.output, area);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    KINOMTL_EXPECT(!refused(valid, scratch), "aligned views and exact scratch sizes are admitted");
    Streams bad = valid;
    bad.input = runtime::view(storage, DType::f16, {4, 64}, 12);
    KINOMTL_EXPECT(refused(bad, scratch), "the input needs half4 alignment");
    bad = valid;
    bad.output = runtime::view(storage, DType::f16, {4, 64}, 1036);
    KINOMTL_EXPECT(refused(bad, scratch), "the output needs half4 alignment");
    bad = valid;
    bad.residual = runtime::view(storage, DType::f16, {4, 64}, 2060);
    KINOMTL_EXPECT(refused(bad, scratch), "the residual needs half4 alignment");
    bad = valid;
    bad.gamma = runtime::view(storage, DType::f32, {64}, 3080);
    KINOMTL_EXPECT(refused(bad, scratch), "gamma needs float4 alignment");
    bad = valid;
    bad.beta = runtime::view(storage, DType::f32, {64}, 3336);
    KINOMTL_EXPECT(refused(bad, scratch), "beta needs float4 alignment");
    const kernels::GroupNormScratch short_partials{
        gpu.new_buffer(partial_bytes - 1, Storage::shared, Residency::activations,
                       "short norm partials"),
        gpu.new_buffer(statistic_bytes, Storage::shared, Residency::activations,
                       "full norm statistics")};
    KINOMTL_EXPECT(refused(valid, short_partials), "one missing byte of partials is refused");
    const kernels::GroupNormScratch short_statistics{
        gpu.new_buffer(partial_bytes, Storage::shared, Residency::activations,
                       "full norm partials"),
        gpu.new_buffer(statistic_bytes - 1, Storage::shared, Residency::activations,
                       "short norm statistics")};
    KINOMTL_EXPECT(refused(valid, short_statistics), "one missing byte of statistics is refused");
}

}  // namespace

int main() {
    return test::run("group_norm", [] {
        runtime::Gpu gpu;
        const kernels::GroupNormKernels kernels(gpu);
        using Out = Case::Out;
        const Case cases[] = {
            {"upscaler norm and SiLU", 105, 1024, 32, 0.0f, 2.0f, false, true, Out::separate},
            {"upscaler residual and SiLU", 70, 1024, 32, 0.3f, 1.5f, true, true,
             Out::over_residual},
            {"plain GroupNorm in place", 33, 1024, 32, -0.5f, 0.7f, false, false, Out::over_input},
            {"groups of 4 channels", 41, 128, 32, 0.0f, 1.0f, true, false, Out::separate},
            {"groups of 64 channels", 64, 256, 4, 0.0f, 1.0f, false, true, Out::separate},
            {"far from zero, small spread", 97, 1024, 32, 8.0f, 0.05f, false, false, Out::separate},
        };
        std::uint64_t seed = 300;
        for (const Case& c : cases) {
            check(gpu, kernels, c, seed);
            seed += 10;
        }
        check_refusals(gpu, kernels);
        check_storage_refusals(gpu, kernels);
    });
}
