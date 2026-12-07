// run_kernel, behind `kinomtl-dev kernel`: from x, weight, eps and weight_offset in a safetensors
// file, it writes out, the weighted RMSNorm of x, whether the file comes from the reference writer
// or from MLX's save_safetensors; from x, weight, bias and the optional rms_eps and fp32_transform,
// the decoder's Winograd convolution, normalizing x when rms_eps is given; an unknown kernel name
// is refused with the known names listed.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "dev/kernel_runs.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/kernels/rms_norm_reference.hpp"
#include "tests/engine/kernels/winograd_reference.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using test::as_bytes;
using test::TemporaryDirectory;

constexpr std::int64_t kWidth = 256;

// Writes `tensors` as MLX's save_safetensors lays a file out: names in order, "__metadata__":
// null, and no padding after the header. One space after the JSON is added when needed so that x
// starts at an odd byte, where it cannot be bound in place. The first validation run failed on a
// file written by MLX, which this layout reproduces.
void write_mlx_layout(const fs::path& path, std::vector<runtime::TensorData> tensors) {
    std::sort(
        tensors.begin(), tensors.end(),
        [](const runtime::TensorData& a, const runtime::TensorData& b) { return a.name < b.name; });
    std::string header = R"({"__metadata__":null)";
    std::uint64_t offset = 0;
    std::uint64_t x_offset = 0;
    for (const runtime::TensorData& tensor : tensors) {
        if (tensor.name == "x") {
            x_offset = offset;
        }
        std::string shape;
        for (const std::int64_t extent : tensor.shape) {
            shape += (shape.empty() ? "" : ",") + std::to_string(extent);
        }
        header += ",\"" + tensor.name + "\":{\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + tensor.bytes.size()) + "],\"dtype\":\"" +
                  std::string(runtime::dtype_name(tensor.dtype)) + "\",\"shape\":[" + shape + "]}";
        offset += tensor.bytes.size();
    }
    header += "}";
    if ((8 + header.size() + x_offset) % 2 == 0) {
        header += " ";
    }
    std::ofstream out(path, std::ios::binary);
    for (int i = 0; i < 8; ++i) {
        out.put(static_cast<char>((header.size() >> (8 * i)) & 0xff));
    }
    out << header;
    for (const runtime::TensorData& tensor : tensors) {
        out.write(reinterpret_cast<const char*>(tensor.bytes.data()),
                  static_cast<std::streamsize>(tensor.bytes.size()));
    }
}

void check_output(const fs::path& output, const std::vector<_Float16>& x,
                  const std::vector<_Float16>& weight, const char* layout) {
    const runtime::SafetensorsFile result(output);
    const runtime::TensorInfo& out = result.tensor("out");
    KINOMTL_EXPECT(
        (out.dtype == runtime::DType::f16 && out.shape == std::vector<std::int64_t>{2, 3, kWidth}),
        std::string(layout) + ": out has x's dtype and shape");
    const std::vector<double> exact =
        test::rms_norm_exact(x, weight, static_cast<std::size_t>(kWidth), 1.0e-6f, 1.0f);
    const auto values = runtime::HostBytes(result.bytes(out)).values<_Float16>();
    const test::Fp16Agreement agreement = test::compare_fp16(values, exact);
    std::print("kernel run, {}: worst error {:.3f} of the tolerance\n", layout, agreement.worst);
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   std::string(layout) +
                       ": out is the weighted RMSNorm of x with the file's eps and weight_offset");
}

// The Winograd convolution's run, from an MLX-layout file (x misaligned) with PixelNorm requested:
// out is the convolution of SiLU(PixelNorm(x)), within the Winograd tolerance of the winograd
// test, and fp32_transform reaches the kernel (its output differs from the FP16 transform's).
void check_winograd_conv3d(const fs::path& directory) {
    const kernels::VolumeShape shape{2, 7, 9, 16};
    constexpr std::int64_t kOut = 24;
    const test::Stored x = test::normal_values(static_cast<std::size_t>(shape.elements()), 3.0f,
                                               runtime::DType::f16, 51);
    const test::Stored weight = test::normal_values(static_cast<std::size_t>(kOut * 16 * 27), 0.05f,
                                                    runtime::DType::bf16, 52);
    const test::Stored bias = test::normal_values(kOut, 0.1f, runtime::DType::bf16, 53);
    const std::vector<float> eps{1.0e-8f};
    std::array<std::vector<std::uint16_t>, 2> outputs;
    for (const int fp32 : {0, 1}) {
        const std::vector<float> flag{static_cast<float>(fp32)};
        const fs::path input = directory / ("conv" + std::to_string(fp32) + ".safetensors");
        const fs::path output = directory / ("conv" + std::to_string(fp32) + "_out.safetensors");
        write_mlx_layout(
            input, {
                       {"x", runtime::DType::f16, {2, 7, 9, 16}, as_bytes(x.bits)},
                       {"weight", runtime::DType::bf16, {kOut, 16, 3, 3, 3}, as_bytes(weight.bits)},
                       {"bias", runtime::DType::bf16, {kOut}, as_bytes(bias.bits)},
                       {"rms_eps", runtime::DType::f32, {}, as_bytes(eps)},
                       {"fp32_transform", runtime::DType::f32, {}, as_bytes(flag)},
                   });
        dev::run_kernel("winograd_conv3d", input, output, nullptr);
        const runtime::SafetensorsFile result(output);
        const runtime::TensorInfo& out = result.tensor("out");
        KINOMTL_EXPECT((out.dtype == runtime::DType::f16 &&
                        out.shape == std::vector<std::int64_t>{2, 7, 9, kOut}),
                       "the convolution's out is F16 [2, 7, 9, 24]");
        const auto bits = runtime::HostBytes(result.bytes(out)).values<std::uint16_t>();
        outputs[fp32].assign(bits.begin(), bits.begin() + out.size / 2);
    }
    const std::vector<double> exact = test::conv_exact(test::conv_input(x.values, shape, true),
                                                       shape, weight.values, bias.values, kOut);
    for (const int fp32 : {0, 1}) {
        if (outputs[fp32].size() != exact.size()) {
            return;
        }
        const test::Deviation error =
            test::measure(runtime::HostBytes(std::as_bytes(std::span(outputs[fp32]))), exact);
        std::print("kernel run, Winograd conv, {} transforms: rms error {:.3g} of rms {:.3g}\n",
                   fp32 ? "FP32" : "FP16", error.rms, error.ref_rms);
        KINOMTL_EXPECT(error.finite &&
                           error.max_abs <= test::kWinogradMaxRelative * error.max_ref &&
                           error.rms <= test::kWinogradRmsRelative * error.ref_rms,
                       "out is the convolution of SiLU(PixelNorm(x))");
    }
    KINOMTL_EXPECT(outputs[0] != outputs[1], "fp32_transform does not reach the kernel");
}

}  // namespace

int main() {
    return kinomtl::test::run("kernel_run", [] {
        const TemporaryDirectory directory;
        const std::vector<_Float16> x =
            test::normal_f16(static_cast<std::size_t>(6 * kWidth), 0.0f, 2.0f, 20261027);
        const std::vector<_Float16> weight =
            test::normal_f16(static_cast<std::size_t>(kWidth), 0.0f, 0.05f, 20261028);
        const std::vector<float> eps{1.0e-6f};
        const std::vector<float> weight_offset{1.0f};
        const std::vector<runtime::TensorData> inputs = {
            {"x", runtime::DType::f16, {2, 3, kWidth}, as_bytes(x)},
            {"weight", runtime::DType::f16, {kWidth}, as_bytes(weight)},
            {"eps", runtime::DType::f32, {}, as_bytes(eps)},
            {"weight_offset", runtime::DType::f32, {}, as_bytes(weight_offset)},
        };
        const char* const kernel = "rms_norm_weighted_fp32_opmath";

        const fs::path aligned = directory.path / "aligned.safetensors";
        runtime::write_safetensors(aligned, nullptr, inputs);
        dev::run_kernel(kernel, aligned, directory.path / "aligned_out.safetensors", nullptr);
        check_output(directory.path / "aligned_out.safetensors", x, weight, "reference writer");

        const fs::path mlx = directory.path / "mlx.safetensors";
        write_mlx_layout(mlx, inputs);
        KINOMTL_EXPECT(!runtime::is_aligned(runtime::SafetensorsFile(mlx).tensor("x")),
                       "the MLX-layout file puts x at an odd byte");
        dev::run_kernel(kernel, mlx, directory.path / "mlx_out.safetensors", nullptr);
        check_output(directory.path / "mlx_out.safetensors", x, weight, "MLX layout");

        check_winograd_conv3d(directory.path);

        try {
            dev::run_kernel("no_such_kernel", aligned, directory.path / "unused.safetensors",
                            nullptr);
            KINOMTL_EXPECT(false, "an unknown kernel name was accepted");
        } catch (const Error& error) {
            KINOMTL_EXPECT(std::string(error.what()).find(kernel) != std::string::npos,
                           std::string("the refusal lists the known kernels: ") + error.what());
        }
    });
}
