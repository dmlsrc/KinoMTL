// rms_norm_weighted_fp32_opmath on the GPU against the exact result computed on the CPU:
// the kernel's FP16 output must be the exact weighted RMSNorm rounded once (the FP32 opmath
// contract), at widths 7 and 3840, which take a threadgroup a row, and at the widths from 4 to
// 1,024 that take a simdgroup a row: the diffusion decoder's 256, 512 and 1,024, one vector, a
// width that leaves lanes idle, and row counts that leave the last threadgroup part empty. A view
// that is not 8-byte aligned takes a threadgroup a row at those widths, to the same contract.
#include "engine/kernels/rms_norm.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/kernels/rms_norm_reference.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

struct Case {
    const char* name;
    std::int64_t rows;
    std::int64_t width;
    float x_scale;
    float weight_mean;
    float weight_stddev;
    float weight_offset;
    float eps;
    std::uint64_t seed;
    std::size_t offset = 0;  // bytes before the input's and output's first element
};

void check_admission(runtime::Gpu& gpu) {
    const kernels::RmsNormWeighted norm(gpu, 4);
    const runtime::Buffer input =
        gpu.new_buffer(16, runtime::Storage::shared, runtime::Residency::activations, "RMS input");
    const runtime::Buffer weight =
        gpu.new_buffer(8, runtime::Storage::shared, runtime::Residency::activations, "RMS weight");
    const runtime::Buffer output =
        gpu.new_buffer(16, runtime::Storage::shared, runtime::Residency::activations, "RMS output");
    const std::array views{runtime::view(input, runtime::DType::f16, {2, 4}),
                           runtime::view(weight, runtime::DType::f16, {4}),
                           runtime::view(output, runtime::DType::f16, {2, 4})};
    const auto refused = [&](const auto& trial, std::string_view reason) {
        std::string problem;
        // Never submit malformed views, including if a regression wrongly admits the encoding.
        runtime::CommandBuffer commands = gpu.begin("RMS admission");
        try {
            norm.encode(commands, trial[0], trial[1], trial[2], 1.0e-6f, 0.0f);
        } catch (const Error& error) {
            problem = error.what();
        }
        KINOMTL_EXPECT(problem.find(reason) != std::string::npos,
                       "RMS must reject the layout before dispatch: " + problem);
    };
    auto strided = views;
    strided[1].strides[0] = 2;
    refused(strided, "the weight must be dense F16");
    for (std::size_t index = 0; index < views.size(); ++index) {
        auto unaligned = views;
        ++unaligned[index].address;
        refused(unaligned, "addresses must be aligned for F16");
    }
}

void check(runtime::Gpu& gpu, const Case& c) {
    const kernels::RmsNormWeighted norm(gpu, static_cast<int>(c.width));
    const auto count = static_cast<std::size_t>(c.rows * c.width);
    const std::vector<_Float16> x = test::normal_f16(count, 0.0f, c.x_scale, c.seed);
    const std::vector<_Float16> w = test::normal_f16(static_cast<std::size_t>(c.width),
                                                     c.weight_mean, c.weight_stddev, c.seed + 1);

    const std::size_t bytes = count * sizeof(_Float16) + c.offset;
    runtime::Buffer x_buffer = gpu.new_buffer(bytes, runtime::Storage::shared,
                                              runtime::Residency::activations, "rms_norm x");
    runtime::Buffer w_buffer = gpu.new_buffer(w.size() * sizeof(_Float16), runtime::Storage::shared,
                                              runtime::Residency::activations, "rms_norm w");
    runtime::Buffer y_buffer = gpu.new_buffer(bytes, runtime::Storage::shared,
                                              runtime::Residency::activations, "rms_norm y");
    const std::size_t first = c.offset / sizeof(_Float16);
    for (std::size_t i = 0; i < count; ++i) {
        x_buffer.bytes().store<_Float16>(first + i, x[i]);
    }
    w_buffer.bytes().copy_from(std::as_bytes(std::span(w)).first(w.size() * sizeof(_Float16)));
    // NaN everywhere first, so an element the kernel never writes fails the comparison.
    for (std::size_t i = 0; i < count + first; ++i) {
        y_buffer.bytes().store<_Float16>(i, test::fp16_nan());
    }

    runtime::CommandBuffer commands = gpu.begin(std::string("rms_norm test: ") + c.name);
    norm.encode(commands, runtime::view(x_buffer, runtime::DType::f16, {c.rows, c.width}, c.offset),
                runtime::view(w_buffer, runtime::DType::f16, {c.width}),
                runtime::view(y_buffer, runtime::DType::f16, {c.rows, c.width}, c.offset), c.eps,
                c.weight_offset);
    gpu.wait(gpu.commit(commands));
    const auto written = y_buffer.bytes().values<_Float16>();
    const std::vector<_Float16> y(written.begin() + static_cast<std::ptrdiff_t>(first),
                                  written.begin() + static_cast<std::ptrdiff_t>(first + count));

    const std::vector<double> exact =
        test::rms_norm_exact(x, w, static_cast<std::size_t>(c.width), c.eps, c.weight_offset);
    const test::Fp16Agreement agreement = test::compare_fp16(y, exact);
    const bool simdgroups = norm.simdgroup_rows() && c.offset % 8 == 0;
    std::print("{}: {:d} x {:d}, {}: worst error {:.3f} of the tolerance, relative L2 {:.3g}\n",
               c.name, static_cast<long long>(c.rows), static_cast<long long>(c.width),
               simdgroups ? std::string("a simdgroup a row")
                          : "threadgroup " + std::to_string(norm.threadgroup_size()),
               agreement.worst, agreement.relative_l2);
    KINOMTL_EXPECT(agreement.all_finite, std::string(c.name) + ": a non-finite output at element " +
                                             std::to_string(agreement.worst_index));
    KINOMTL_EXPECT(agreement.worst <= 1.0,
                   std::string(c.name) + ": element " + std::to_string(agreement.worst_index) +
                       " is " + std::to_string(static_cast<double>(y[agreement.worst_index])) +
                       ", exact " + std::to_string(exact[agreement.worst_index]));
}

}  // namespace

int main() {
    return kinomtl::test::run("rms_norm", [] {
        runtime::Gpu gpu;
        check_admission(gpu);
        check(gpu, {"short row with inactive SIMD lanes", 3, 7, 1.0f, 1.0f, 0.1f, 0.0f, 1.0e-6f,
                    20261029});
        // Gemma's per-head width: a 64-thread threadgroup. Inputs small enough that eps is as
        // large as the mean square, so eps must enter the root.
        check(gpu, {"per-head width, eps comparable to the mean square", 5, 256, 1.0e-3f, 1.0f,
                    0.1f, 0.0f, 1.0e-6f, 20261023});
        // Gemma 3's hidden width with its 1 + w weights: a full 256-thread threadgroup, eight
        // simdgroups, and a last pass in which a quarter of the threads have nothing to read.
        check(gpu, {"Gemma 3 hidden width with weight offset 1", 3, 3840, 4.0f, 0.0f, 0.02f, 1.0f,
                    1.0e-6f, 20261024});
        // A simdgroup a row: the diffusion decoder's widths, each with a part-empty last
        // threadgroup of eight rows; one 4-element vector; lanes left idle; and the weight offset.
        check(gpu, {"diffusion decoder, 256 features", 75, 256, 1.5f, 1.0f, 0.2f, 0.0f, 1.0e-6f,
                    20261109});
        check(gpu, {"diffusion decoder, 512 features", 13, 512, 1.5f, 1.0f, 0.2f, 0.0f, 1.0e-6f,
                    20261110});
        check(gpu, {"diffusion decoder, 1,024 features", 9, 1024, 1.5f, 1.0f, 0.2f, 0.0f, 1.0e-6f,
                    20261111});
        check(gpu, {"one vector a row", 17, 4, 1.0f, 1.0f, 0.1f, 0.0f, 1.0e-6f, 20261112});
        check(gpu, {"96 features, lanes idle, weight offset 1", 11, 96, 2.0f, 0.0f, 0.05f, 1.0f,
                    1.0e-6f, 20261113});
        // Views 2 bytes past 8-byte alignment take a threadgroup a row.
        check(gpu, {"256 features, views not 8-byte aligned", 11, 256, 1.5f, 1.0f, 0.2f, 0.0f,
                    1.0e-6f, 20261114, 2});
    });
}
