// LTX's output head against the same head in double: proj_out(LayerNorm(x) * (1 + scale) + shift)
// with shift = table[0] + embedded and scale = table[1] + embedded, at the video width with one
// embedded timestep for every token and at the audio width with three, each token naming its own,
// over inputs whose mean is far from zero: FP16 hidden states modulated in place, and F32 ones,
// far enough from zero that rounding them to FP16 would show, modulated into FP16 rows of their
// own. Each output lies within a bound carried through the modulated rows' FP16 rounding, FP32
// arithmetic including the norm's sums, and the projection's FP32 sums.
#include "engine/models/ltx2/output_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/layers/linear.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;

// The worst error an FP32 sum may make, relative to the sum of its terms' magnitudes.
constexpr double kSumTolerance = 1.0 / 65536.0;
constexpr std::int64_t kLatent = 128;
constexpr float kEps = 1e-6f;

struct HeadCase {
    const char* name;
    int width;
    std::int64_t tokens;
    int rows;  // embedded timesteps; with more than one, each token names its own
    float x_mean;
    float x_stddev;
    std::uint64_t seed;
    DType hidden = DType::f16;
};

// The hidden states as the head reads them: FP16 values, or F32 values that FP16 cannot hold.
std::vector<double> hidden_values(const HeadCase& c, std::int64_t count) {
    std::vector<double> values(static_cast<std::size_t>(count));
    if (c.hidden == DType::f16) {
        const std::vector<_Float16> x =
            test::normal_f16(values.size(), c.x_mean, c.x_stddev, c.seed);
        std::copy(x.begin(), x.end(), values.begin());
        return values;
    }
    std::mt19937_64 generator(c.seed);
    std::normal_distribution<float> normal(c.x_mean, c.x_stddev);
    for (double& value : values) {
        value = static_cast<double>(normal(generator));
    }
    return values;
}

using test::shared;

void check(runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const HeadCase& c) {
    const std::int64_t width = c.width;
    const std::vector<double> x = hidden_values(c, c.tokens * width);
    const std::vector<_Float16> embedded =
        test::normal_f16(static_cast<std::size_t>(c.rows * width), 0.0f, 0.5f, c.seed + 1);
    const std::vector<_Float16> table_half =
        test::normal_f16(static_cast<std::size_t>(2 * width), 0.0f, 0.3f, c.seed + 2);
    std::vector<float> table(table_half.begin(), table_half.end());
    const test::Stored weight =
        test::normal_values(static_cast<std::size_t>(kLatent * width),
                            1.0f / std::sqrt(static_cast<float>(width)), DType::bf16, c.seed + 3);
    const test::Stored bias =
        test::normal_values(static_cast<std::size_t>(kLatent), 0.3f, DType::bf16, c.seed + 4);
    std::vector<std::uint32_t> token_rows(static_cast<std::size_t>(c.tokens), 0);
    for (std::int64_t t = 0; t < c.tokens; ++t) {
        token_rows[static_cast<std::size_t>(t)] = static_cast<std::uint32_t>((t * 7 + 1) % c.rows);
    }

    Buffer x_buffer = shared(gpu, Signal::bytes(c.hidden, c.tokens, width, 0), "head x");
    Buffer modulated_buffer =
        shared(gpu, Signal::bytes(DType::f16, c.tokens, width, 0), "head modulated rows");
    Buffer out_buffer = shared(gpu, Signal::bytes(DType::f16, c.tokens, kLatent, 0), "head out");
    Buffer embedded_buffer = shared(gpu, embedded.size() * 2, "head embedded");
    Buffer table_buffer = shared(gpu, table.size() * 4, "head table");
    Buffer weight_buffer = shared(gpu, weight.bits.size() * 2, "proj_out weight");
    Buffer bias_buffer = shared(gpu, bias.bits.size() * 2, "proj_out bias");
    Buffer rows_buffer = shared(gpu, token_rows.size() * 4, "head token rows");
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (c.hidden == DType::f16) {
            x_buffer.bytes().store<_Float16>(i, static_cast<_Float16>(x[i]));
        } else {
            x_buffer.bytes().store<float>(i, static_cast<float>(x[i]));
        }
    }
    embedded_buffer.bytes().copy_from(
        std::as_bytes(std::span(embedded)).first(embedded.size() * 2));
    table_buffer.bytes().copy_from(std::as_bytes(std::span(table)).first(table.size() * 4));
    weight_buffer.bytes().copy_from(
        std::as_bytes(std::span(weight.bits)).first(weight.bits.size() * 2));
    bias_buffer.bytes().copy_from(std::as_bytes(std::span(bias.bits)).first(bias.bits.size() * 2));
    rows_buffer.bytes().copy_from(
        std::as_bytes(std::span(token_rows)).first(token_rows.size() * 4));
    const auto out = out_buffer.bytes().values<_Float16>();
    for (std::int64_t i = 0; i < c.tokens * kLatent; ++i) {
        out_buffer.bytes().store<_Float16>(static_cast<std::size_t>(i), test::fp16_nan());
    }

    const runtime::TensorView bias_view = runtime::view(bias_buffer, DType::bf16, {kLatent});
    const layers::Linear proj_out(gpu, kernels,
                                  runtime::view(weight_buffer, DType::bf16, {kLatent, width}),
                                  &bias_view, {}, "proj_out");
    runtime::CommandBuffer prepare = gpu.begin("output head test: prepare proj_out");
    proj_out.prepare(prepare);
    gpu.wait(gpu.commit(prepare));
    const ltx2::OutputHead head(gpu, c.width, 4, c.hidden);
    const Signal x_signal = Signal::in(x_buffer, c.hidden, c.tokens, width, 0);
    // FP16 hidden states are modulated in place, as the transformer does; F32 ones apart.
    const Signal modulated = c.hidden == DType::f16
                                 ? x_signal
                                 : Signal::in(modulated_buffer, DType::f16, c.tokens, width, 0);
    runtime::CommandBuffer commands = gpu.begin(std::string("output head test: ") + c.name);
    head.encode(kernels, commands, proj_out, runtime::view(table_buffer, DType::f32, {2, width}),
                runtime::view(embedded_buffer, DType::f16, {c.rows, width}),
                c.rows > 1 ? rows_buffer.gpu_address() : 0, x_signal, modulated,
                Signal::in(out_buffer, DType::f16, c.tokens, kLatent, 0), kEps);
    gpu.wait(gpu.commit(commands));

    double worst = 0.0;
    std::size_t worst_index = 0;
    std::vector<double> y(static_cast<std::size_t>(width)), y_error(y.size());
    for (std::int64_t t = 0; t < c.tokens; ++t) {
        double sum = 0.0, magnitude = 0.0;
        for (std::int64_t n = 0; n < width; ++n) {
            sum += x[static_cast<std::size_t>(t * width + n)];
            magnitude += std::fabs(x[static_cast<std::size_t>(t * width + n)]);
        }
        const double mean = sum / static_cast<double>(width);
        // The kernel's F32 tree sums move the mean by at most log2(width) roundings of the
        // magnitudes' sum.
        const double mean_error = std::log2(static_cast<double>(width)) *
                                  std::numeric_limits<float>::epsilon() * magnitude /
                                  static_cast<double>(width);
        double deviations = 0.0;
        for (std::int64_t n = 0; n < width; ++n) {
            const double d = x[static_cast<std::size_t>(t * width + n)] - mean;
            deviations += d * d;
        }
        const double inverse = 1.0 / std::sqrt(deviations / static_cast<double>(width) + kEps);
        const std::int64_t r = c.rows > 1 ? token_rows[static_cast<std::size_t>(t)] : 0;
        for (std::int64_t n = 0; n < width; ++n) {
            const double e = static_cast<double>(embedded[static_cast<std::size_t>(r * width + n)]);
            const double h = static_cast<double>(table[static_cast<std::size_t>(n)]) + e;
            const double s = static_cast<double>(table[static_cast<std::size_t>(width + n)]) + e;
            const double normalized = (x[static_cast<std::size_t>(t * width + n)] - mean) * inverse;
            const auto i = static_cast<std::size_t>(n);
            y[i] = normalized * (1.0 + s) + h;
            // Rounded once to FP16 after FP32 norm and modulation arithmetic, the scale and shift
            // F32 sums of the table and the embedded row.
            y_error[i] = test::kFp16Tolerance * test::fp16_half_spacing(y[i]) +
                         4e-6 * (std::fabs(normalized * (1.0 + s)) + std::fabs(h)) +
                         1e-7 * (std::fabs(normalized * s) + std::fabs(h)) +
                         mean_error * inverse * std::fabs(1.0 + s);
        }
        for (std::int64_t j = 0; j < kLatent; ++j) {
            double value = bias.values[static_cast<std::size_t>(j)];
            double terms = std::fabs(value), propagated = 0.0;
            for (std::int64_t n = 0; n < width; ++n) {
                const double w = static_cast<double>(
                    static_cast<_Float16>(weight.values[static_cast<std::size_t>(j * width + n)]));
                value += w * y[static_cast<std::size_t>(n)];
                terms += std::fabs(w * y[static_cast<std::size_t>(n)]);
                propagated += std::fabs(w) * y_error[static_cast<std::size_t>(n)];
            }
            const double bound = propagated + kSumTolerance * terms +
                                 test::kFp16Tolerance * test::fp16_half_spacing(value);
            const auto index = static_cast<std::size_t>(t * kLatent + j);
            const double ratio = std::fabs(static_cast<double>(out[index]) - value) / bound;
            if (!(ratio <= worst)) {
                worst = ratio;
                worst_index = index;
            }
        }
    }
    std::print("{}: worst error {:.3f} of the bound (output {:d})\n", c.name, worst, worst_index);
    KINOMTL_EXPECT(worst <= 1.0, std::string(c.name) + ": output " + std::to_string(worst_index) +
                                     " is " +
                                     std::to_string(static_cast<double>(out[worst_index])));
}

}  // namespace

int main() {
    return kinomtl::test::run("output_head", [] {
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        check(gpu, kernels, {"video width, one embedded timestep", 4096, 37, 1, 6.0f, 2.0f, 61});
        check(gpu, kernels,
              {"audio width, three embedded timesteps", 2048, 37, 3, -4.0f, 1.0f, 62});
        // Where FP16's spacing is 2, three times the spread would read as noise.
        check(gpu, kernels,
              {"video width, F32 hidden states", 4096, 37, 1, 3000.0f, 3.0f, 63, DType::f32});
        check(gpu, kernels,
              {"audio width, F32 hidden states, three embedded timesteps", 2048, 37, 3, -300.0f,
               30.0f, 64, DType::f32});
    });
}
