// LTX's timestep path. The sinusoid against cos and sin of t * exp(-ln(10000) * i / half) in
// double, at the 256 features LTX reads and at 8, for timesteps from 0 to 1000: each feature lies
// within 1.125 half-spacings of the exact value plus what the FP32 frequencies and arguments
// LTX computes can move it. AdaLN's path over three timesteps of a small checkpoint against the
// same path in double: the embedded timestep, linear_2(silu(linear_1(sinusoid))), and the
// modulation rows, linear(silu(embedded)), each within a bound carried through every FP16
// rounding and FP32 sum before it. More timesteps than the path has rows for are refused.
#include "engine/models/ltx2/timestep.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <print>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::AdaLn;
using ltx2::AdaLnWeights;
using runtime::DType;

// The worst error an FP32 sum may make, relative to the sum of its terms' magnitudes.
constexpr double kSumTolerance = 1.0 / 65536.0;

void check_features(float t, int count) {
    std::vector<_Float16> out(static_cast<std::size_t>(count));
    ltx2::timestep_features(t, out);
    const int half = count / 2;
    double worst = 0.0;
    int worst_index = 0;
    for (int i = 0; i < half; ++i) {
        const double exponent = -std::log(10000.0) * i / half;
        const double argument = static_cast<double>(t) * std::exp(exponent);
        // FP32 rounds -ln(10000), its product with i and the quotient, each by half a unit
        // relative, and expf and the product with t add a unit or so: the argument moves by a few
        // units of 2^-24 of the frequency's exponent and of the argument itself.
        const double moved = std::fabs(argument) * (3.0 * std::fabs(exponent) + 4.0) * 0x1p-24;
        for (const auto& [index, exact] :
             {std::pair{i, std::cos(argument)}, std::pair{half + i, std::sin(argument)}}) {
            const double bound = test::kFp16Tolerance * test::fp16_half_spacing(exact) + moved;
            const double ratio =
                std::fabs(static_cast<double>(out[static_cast<std::size_t>(index)]) - exact) /
                bound;
            if (!(ratio <= worst)) {
                worst = ratio;
                worst_index = index;
            }
        }
    }
    std::print(
        "sinusoid of t = {:.6g}, {:d} features: worst error {:.3f} of the bound (feature {:d})\n",
        static_cast<double>(t), count, worst, worst_index);
    KINOMTL_EXPECT(
        worst <= 1.0,
        "the sinusoid of t = " + std::to_string(t) + " has feature " + std::to_string(worst_index) +
            " = " +
            std::to_string(static_cast<double>(out[static_cast<std::size_t>(worst_index)])));
}

// Exact values and the bound on a GPU result's distance from them.
struct Bounded {
    std::vector<double> value;
    std::vector<double> error;
};

// y = x W^T + b over `rows` rows, W [out, in] rounded to FP16 as the bind keeps it, from inputs
// within x.error of x.value: the exact y, and the bound on an FP32 accumulation of it, the
// propagated input error plus kSumTolerance of the terms' magnitudes.
Bounded linear(const Bounded& x, std::int64_t rows, std::int64_t in, const std::vector<double>& w,
               const std::vector<double>& b, std::int64_t out) {
    Bounded y{std::vector<double>(static_cast<std::size_t>(rows * out)),
              std::vector<double>(static_cast<std::size_t>(rows * out))};
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t n = 0; n < out; ++n) {
            double sum = b[static_cast<std::size_t>(n)];
            double terms = std::fabs(sum), propagated = 0.0;
            for (std::int64_t k = 0; k < in; ++k) {
                const double weight = static_cast<double>(
                    static_cast<_Float16>(w[static_cast<std::size_t>(n * in + k)]));
                const auto i = static_cast<std::size_t>(r * in + k);
                sum += x.value[i] * weight;
                terms += std::fabs(x.value[i] * weight);
                propagated += std::fabs(weight) * x.error[i];
            }
            y.value[static_cast<std::size_t>(r * out + n)] = sum;
            y.error[static_cast<std::size_t>(r * out + n)] = propagated + kSumTolerance * terms;
        }
    }
    return y;
}

// SiLU in FP32 of values within their errors: its slope is at most 1.1.
Bounded silu(Bounded x) {
    for (std::size_t i = 0; i < x.value.size(); ++i) {
        x.value[i] = x.value[i] / (1.0 + std::exp(-x.value[i]));
        x.error[i] = 1.1 * x.error[i] + 0x1p-22 * std::fabs(x.value[i]);
    }
    return x;
}

// Values rounded once to FP16.
Bounded rounded(Bounded x) {
    for (std::size_t i = 0; i < x.value.size(); ++i) {
        x.error[i] += test::kFp16Tolerance * test::fp16_half_spacing(x.value[i]);
    }
    return x;
}

void expect_within(const runtime::TensorView& view, const Bounded& exact, const std::string& name) {
    const auto gpu = view.host.values<_Float16>();
    KINOMTL_EXPECT(view.numel() == static_cast<std::int64_t>(exact.value.size()),
                   name + " has " + std::to_string(view.numel()) + " values, not " +
                       std::to_string(exact.value.size()));
    if (view.numel() != static_cast<std::int64_t>(exact.value.size())) {
        return;
    }
    double worst = 0.0;
    std::size_t worst_index = 0;
    for (std::size_t i = 0; i < exact.value.size(); ++i) {
        const double ratio =
            std::fabs(static_cast<double>(gpu[i]) - exact.value[i]) / exact.error[i];
        if (!(ratio <= worst)) {
            worst = ratio;
            worst_index = i;
        }
    }
    std::print("{}: worst error {:.3f} of the bound (value {:d})\n", name.c_str(), worst,
               worst_index);
    KINOMTL_EXPECT(worst <= 1.0, name + ": value " + std::to_string(worst_index) + " is " +
                                     std::to_string(static_cast<double>(gpu[worst_index])) +
                                     ", exact " + std::to_string(exact.value[worst_index]));
}

constexpr int kWidth = 256, kFeatures = 256, kCount = 9, kMaxRows = 4;
const std::string kPrefix = "adaln_single.";

void check_path(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                const std::filesystem::path& directory) {
    const std::string l1 = kPrefix + "emb.timestep_embedder.linear_1";
    const std::string l2 = kPrefix + "emb.timestep_embedder.linear_2";
    const std::string l3 = kPrefix + "linear";
    std::vector<test::Entry> entries;
    for (const auto& [name, out, in] :
         {std::tuple{l1, kWidth, kFeatures}, {l2, kWidth, kWidth}, {l3, kCount * kWidth, kWidth}}) {
        entries.push_back({name + ".weight", DType::bf16, {out, in}});
        entries.push_back({name + ".bias", DType::bf16, {out}});
    }
    const std::filesystem::path path = directory / "adaln.safetensors";
    const test::Checkpoint checkpoint = test::write_checkpoint(path, entries, 1024);
    const runtime::SafetensorsFile file(path);
    runtime::FileStage stage(gpu, file, runtime::Residency::activations);
    stage.read([](const runtime::TensorInfo&) { return true; });
    const AdaLnWeights weights(gpu, kernels, stage, kPrefix, kWidth, kFeatures, kCount);
    runtime::CommandBuffer prepare = gpu.begin("timestep test: prepare");
    weights.prepare(prepare);
    gpu.wait(gpu.commit(prepare));

    // A high-noise step, a conditioning token's zero, and one between.
    const std::vector<float> timesteps = {997.25f, 0.0f, 421.5f};
    const auto rows = static_cast<std::int64_t>(timesteps.size());
    AdaLn adaln(gpu, weights, kMaxRows);
    runtime::CommandBuffer commands = gpu.begin("timestep test: AdaLN path");
    adaln.encode(kernels, commands, timesteps);
    gpu.wait(gpu.commit(commands));
    KINOMTL_EXPECT(adaln.rows() == rows, "the path ran " + std::to_string(adaln.rows()) +
                                             " rows, not " + std::to_string(rows));

    Bounded sinusoid{std::vector<double>(static_cast<std::size_t>(rows * kFeatures)),
                     std::vector<double>(static_cast<std::size_t>(rows * kFeatures), 0.0)};
    std::vector<_Float16> features(kFeatures);
    for (std::int64_t r = 0; r < rows; ++r) {
        ltx2::timestep_features(timesteps[static_cast<std::size_t>(r)], features);
        for (int i = 0; i < kFeatures; ++i) {
            sinusoid.value[static_cast<std::size_t>(r * kFeatures + i)] =
                static_cast<double>(features[static_cast<std::size_t>(i)]);
        }
    }
    const auto& v = checkpoint.values;
    const Bounded hidden = rounded(
        silu(linear(sinusoid, rows, kFeatures, v.at(l1 + ".weight"), v.at(l1 + ".bias"), kWidth)));
    const Bounded embedding =
        linear(hidden, rows, kWidth, v.at(l2 + ".weight"), v.at(l2 + ".bias"), kWidth);
    const Bounded activated = rounded(silu(embedding));
    const Bounded modulation = rounded(linear(activated, rows, kWidth, v.at(l3 + ".weight"),
                                              v.at(l3 + ".bias"), std::int64_t{kCount} * kWidth));
    const runtime::TensorView embedded = adaln.embedded();
    KINOMTL_EXPECT(embedded.rank == 2 && embedded.dim(0) == rows && embedded.dim(1) == kWidth,
                   "the embedded timesteps are " + embedded.describe());
    const runtime::TensorView rows_view = adaln.modulation();
    KINOMTL_EXPECT(rows_view.rank == 3 && rows_view.dim(0) == rows && rows_view.dim(1) == kCount &&
                       rows_view.dim(2) == kWidth,
                   "the modulation rows are " + rows_view.describe());
    expect_within(embedded, rounded(embedding), "embedded timesteps");
    expect_within(rows_view, modulation, "modulation rows");

    // Five timesteps do not fit four rows.
    const std::vector<float> too_many(kMaxRows + 1, 500.0f);
    std::string message;
    try {
        runtime::CommandBuffer refused = gpu.begin("timestep test: too many rows");
        adaln.encode(kernels, refused, too_many);
    } catch (const Error& error) {
        message = error.what();
    }
    std::print("too many timesteps: {}\n", message.c_str());
    KINOMTL_EXPECT(message.find("timesteps") != std::string::npos,
                   "more timesteps than the path's rows were not refused before their sinusoids "
                   "were written: \"" +
                       message + "\"");
}

}  // namespace

int main() {
    return kinomtl::test::run("timestep", [] {
        for (const float t : {0.0f, 1.0f, 421.5f, 997.25f, 1000.0f}) {
            check_features(t, 256);
        }
        check_features(1000.0f, 8);
        const test::TemporaryDirectory directory;
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        check_path(gpu, kernels, directory.path);
    });
}
