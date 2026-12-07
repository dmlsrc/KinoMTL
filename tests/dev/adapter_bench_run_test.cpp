// kinomtl-adapter-bench's run (dev/adapter_bench_run.hpp) on a checkpoint whose one target is FP8
// E4M3 with its scale: 1024 x 1024, the bench's smallest shape, its codes 1, 0.5, -1 and 2 in turn
// at a scale of 0.01, and a rank-1 adapter whose factors are 0.01 and 0.02 throughout. Each case
// saves the weights a run fuses, within an F16 step: each code times the scale, rounded once to
// F16, plus the change at the case's strength, 0.5 for one term and 0.375 for two; never the codes
// alone.
#include "dev/adapter_bench_run.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <print>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using runtime::DType;

constexpr std::int64_t kSide = 1024;
constexpr float kScale = 0.01f;
constexpr float kDown = 0.01f;  // every value of lora_A
constexpr float kUp = 0.02f;    // every value of lora_B
// E4M3 codes and the values they decode to.
constexpr std::array<std::uint8_t, 4> kCodes = {0x38, 0x30, 0xB8, 0x40};
constexpr std::array<float, 4> kDecoded = {1.0f, 0.5f, -1.0f, 2.0f};
const std::string kTarget = "transformer_blocks.0.attn1.to_q";

void write_inputs(const fs::path& checkpoint, const fs::path& adapter) {
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(kSide * kSide));
    for (std::size_t i = 0; i < codes.size(); ++i) {
        codes[i] = kCodes[i % kCodes.size()];
    }
    const std::vector<float> scale = {kScale};
    const std::string weight = "model.diffusion_model." + kTarget + ".weight";
    const runtime::TensorData stored[] = {
        {weight, DType::f8_e4m3, {kSide, kSide}, std::as_bytes(std::span(codes))},
        {weight + "_scale", DType::f32, {}, std::as_bytes(std::span(scale))}};
    runtime::write_safetensors(checkpoint, nullptr, stored);
    const std::vector<float> down(static_cast<std::size_t>(kSide), kDown);
    const std::vector<float> up(static_cast<std::size_t>(kSide), kUp);
    const runtime::TensorData factors[] = {
        {kTarget + ".lora_A.weight", DType::f32, {1, kSide}, std::as_bytes(std::span(down))},
        {kTarget + ".lora_B.weight", DType::f32, {kSide, 1}, std::as_bytes(std::span(up))}};
    runtime::write_safetensors(adapter, nullptr, factors);
}

// The largest difference of the saved weight from what a run fuses at `strength`, in F16 steps of
// the expected value.
double worst_steps(const fs::path& saved, float strength) {
    const runtime::SafetensorsFile file(saved);
    const runtime::TensorInfo& info = file.tensor("weight");
    KINOMTL_EXPECT(
        (info.dtype == DType::f16 && info.shape == std::vector<std::int64_t>{kSide, kSide}),
        saved.filename().string() + " holds F16 [1024, 1024]");
    const auto values = runtime::HostBytes(file.bytes(info)).values<_Float16>();
    double worst = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto base = static_cast<_Float16>(kDecoded[i % kDecoded.size()] * kScale);
        const auto expected =
            static_cast<_Float16>(static_cast<float>(base) + strength * (kUp * kDown));
        const double step = std::ldexp(1.0, std::ilogb(static_cast<double>(expected)) - 10);
        worst = std::max(
            worst,
            std::fabs(static_cast<double>(values[i]) - static_cast<double>(expected)) / step);
    }
    return worst;
}

}  // namespace

int main() {
    return test::run("adapter_bench_run", [] {
        const test::TemporaryDirectory directory;
        const fs::path checkpoint = directory.path / "checkpoint.safetensors";
        const fs::path adapter = directory.path / "adapter.safetensors";
        write_inputs(checkpoint, adapter);
        const fs::path output = directory.path / "bench";
        dev::run_adapter_bench(adapter, output, false, false, 1, 0, 0.5, -0.125, checkpoint);
        // The pair at 0.5, then the same pair again at -0.125.
        for (const auto& [terms, strength] : {std::pair{1, 0.5f}, std::pair{2, 0.375f}}) {
            const double worst =
                worst_steps(output / std::format("shape-0-terms-{}.safetensors", terms), strength);
            std::print("{} term(s): worst {:.2f} F16 steps from the scaled codes plus the change\n",
                       terms, worst);
            KINOMTL_EXPECT(worst <= 1.0, std::format("{} term(s): the saved weights are the FP8 "
                                                     "codes times their scale plus the change",
                                                     terms));
        }
    });
}
