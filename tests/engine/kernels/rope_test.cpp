// The fused query/key norm and split RoPE against exact results in double: weighted RMSNorm over
// each row, then each head's halves rotated by the angle of their pair, the FP32 product of the
// token's scaled position on the pair's axis and the pair's frequency, with the pairs before
// `padding` unrotated. At the video self-attention's 32 heads of 128 over three axes (the grid
// leaves two pairs unrotated) and the audio and A/V attentions' 32 heads of 64 over one axis, in
// place, with positions strided wider than their axes, with inputs small enough that eps must
// enter the root, and with no axes, normalized only. Each FP16 output lies within 1.125
// half-spacings of the exact value plus what its FP32 arithmetic can add. The grids have a split
// RoPE's form: 4096 features over three axes, two pairs unrotated.
#include "engine/kernels/rope.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using test::upload;

// A grid of the form a split RoPE lays out over `axes` axes: count = width / (2 axes) frequencies
// theta^(i / (count - 1)) * pi / 2, computed in double and narrowed, and the pairs left over
// unrotated first; with no axes, every pair unrotated.
struct Grid {
    std::vector<float> frequencies;
    int padding = 0;
};

Grid grid_for(int width, int axes) {
    if (axes == 0) {
        return {{0.0f}, width / 2};
    }
    const int count = width / (2 * axes);
    Grid grid;
    for (int i = 0; i < count; ++i) {
        const double exponent = count == 1 ? 0.0 : static_cast<double>(i) / (count - 1);
        grid.frequencies.push_back(
            static_cast<float>(std::pow(10000.0, exponent) * std::numbers::pi / 2));
    }
    grid.padding = width / 2 - count * axes;
    return grid;
}

struct Case {
    const char* name;
    std::int64_t tokens;
    int heads;
    int head_dim;
    int axes;
    int position_stride;  // 0 for the axes
    bool in_place;
    float x_stddev;
    std::uint64_t seed;
};

void check(runtime::Gpu& gpu, const Case& c) {
    const int width = c.heads * c.head_dim;
    // No axes: the rows are only normalized, every pair unrotated.
    const Grid grid = grid_for(width, c.axes);
    const kernels::RmsNormRope kernel(gpu, c.heads, c.head_dim, c.axes);
    const auto count = static_cast<std::size_t>(c.tokens * width);
    const std::vector<_Float16> x = test::normal_f16(count, 0.0f, c.x_stddev, c.seed);
    const std::vector<_Float16> w =
        test::normal_f16(static_cast<std::size_t>(width), 1.0f, 0.1f, c.seed + 1);
    const int stride = c.position_stride == 0 ? std::max(c.axes, 1) : c.position_stride;
    std::vector<float> positions(static_cast<std::size_t>(c.tokens * stride));
    std::mt19937_64 generator(c.seed + 2);
    std::uniform_real_distribution<float> scaled(-1.0f, 1.0f);
    for (float& position : positions) {
        position = scaled(generator);
    }
    Buffer x_buffer = upload(gpu, x, "rope x");
    Buffer w_buffer = upload(gpu, w, "rope w");
    Buffer positions_buffer = upload(gpu, positions, "rope positions");
    Buffer grid_buffer = upload(gpu, grid.frequencies, "rope grid");
    Buffer out_buffer =
        gpu.new_buffer(count * 2, Storage::shared, Residency::activations, "rope out");
    for (std::size_t index = 0; index < count; ++index) {
        out_buffer.bytes().store<_Float16>(index, test::fp16_nan());
    }
    const Buffer& destination = c.in_place ? x_buffer : out_buffer;
    const kernels::RopeAngles angles{positions_buffer.gpu_address(), c.position_stride,
                                     grid_buffer.gpu_address(), c.axes, grid.padding};
    constexpr float kEps = 1e-6f;
    runtime::CommandBuffer commands = gpu.begin(std::string("rope test: ") + c.name);
    kernel.encode(commands, runtime::view(x_buffer, DType::f16, {c.tokens, width}),
                  runtime::view(w_buffer, DType::f16, {width}),
                  runtime::view(destination, DType::f16, {c.tokens, width}), angles, kEps);
    gpu.wait(gpu.commit(commands));

    const auto result = destination.bytes().values<_Float16>();
    const int half = c.head_dim / 2;
    double worst = 0.0;
    std::size_t worst_index = 0;
    bool finite = true;
    for (std::int64_t t = 0; t < c.tokens; ++t) {
        const std::size_t row = static_cast<std::size_t>(t * width);
        double sum_squares = 0.0;
        for (int n = 0; n < width; ++n) {
            const double value = static_cast<double>(x[row + static_cast<std::size_t>(n)]);
            sum_squares += value * value;
        }
        const double inverse_rms = 1.0 / std::sqrt(sum_squares / width + kEps);
        for (int h = 0; h < c.heads; ++h) {
            for (int i = 0; i < half; ++i) {
                const std::size_t a = row + static_cast<std::size_t>(h * c.head_dim + i);
                const std::size_t b = a + static_cast<std::size_t>(half);
                const double n_first =
                    static_cast<double>(x[a]) * inverse_rms * static_cast<double>(w[a - row]);
                const double n_second =
                    static_cast<double>(x[b]) * inverse_rms * static_cast<double>(w[b - row]);
                double cosine = 1.0, sine = 0.0;
                const int pair = h * half + i;
                if (pair >= grid.padding) {
                    const int m = pair - grid.padding;
                    // The angle as the kernel computes it: one FP32 product.
                    const float angle =
                        positions[static_cast<std::size_t>(t * stride + m % c.axes)] *
                        grid.frequencies[static_cast<std::size_t>(m / c.axes)];
                    cosine = std::cos(static_cast<double>(angle));
                    sine = std::sin(static_cast<double>(angle));
                }
                const std::array<double, 2> exact = {n_first * cosine - n_second * sine,
                                                     n_first * sine + n_second * cosine};
                const std::array<std::size_t, 2> at = {a, b};
                for (int e = 0; e < 2; ++e) {
                    const double value = static_cast<double>(result[at[e]]);
                    finite = finite && std::isfinite(value);
                    const double bound = test::kFp16Tolerance * test::fp16_half_spacing(exact[e]) +
                                         4e-6 * (std::fabs(n_first) + std::fabs(n_second));
                    const double ratio = std::fabs(value - exact[e]) / bound;
                    if (!(ratio <= worst)) {
                        worst = ratio;
                        worst_index = at[e];
                    }
                }
            }
        }
    }
    std::print("{}: worst error {:.3f} of the bound (element {:d})\n", c.name, worst, worst_index);
    KINOMTL_EXPECT(finite, std::string(c.name) + ": an output is not finite");
    KINOMTL_EXPECT(worst <= 1.0, std::string(c.name) + ": element " + std::to_string(worst_index) +
                                     " is off by " + std::to_string(worst) + " of its bound");
}

void check_refusals(runtime::Gpu& gpu) {
    // Reuse the specialization exercised by the strided-position numerical case.
    const kernels::RmsNormRope kernel(gpu, 4, 64, 3);
    Buffer storage =
        gpu.new_buffer(4096, Storage::shared, Residency::activations, "rope refusal storage");
    const runtime::TensorView input = runtime::view(storage, DType::f16, {1, 256}, 8);
    const runtime::TensorView weight = runtime::view(storage, DType::f16, {256}, 1032);
    const runtime::TensorView output = runtime::view(storage, DType::f16, {1, 256}, 2056);
    const kernels::RopeAngles angles{storage.gpu_address() + 3076, 3, storage.gpu_address() + 3092,
                                     3, 2};
    const auto refused = [&](const runtime::TensorView& x, const runtime::TensorView& w,
                             const runtime::TensorView& out, const kernels::RopeAngles& rotary) {
        // No submission even if validation regresses: these views must never reach the GPU.
        runtime::CommandBuffer commands = gpu.begin("rope refusal");
        try {
            kernel.encode(commands, x, w, out, rotary, 1e-5f);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    KINOMTL_EXPECT(!refused(input, weight, output, angles),
                   "aligned dense RoPE inputs are admitted");
    runtime::TensorView strided_weight = runtime::view(storage, DType::f16, {512}, 1032);
    strided_weight.shape[0] = 256;
    strided_weight.strides[0] = 2;
    KINOMTL_EXPECT(refused(input, strided_weight, output, angles), "strided weights are refused");
    KINOMTL_EXPECT(
        refused(runtime::view(storage, DType::f16, {1, 256}, 12), weight, output, angles),
        "the RoPE input needs half4 alignment");
    KINOMTL_EXPECT(refused(input, runtime::view(storage, DType::f16, {256}, 1036), output, angles),
                   "the RoPE weight needs half4 alignment");
    KINOMTL_EXPECT(
        refused(input, weight, runtime::view(storage, DType::f16, {1, 256}, 2060), angles),
        "the RoPE output needs half4 alignment");
    kernels::RopeAngles bad = angles;
    bad.positions += 2;
    KINOMTL_EXPECT(refused(input, weight, output, bad), "RoPE positions need F32 alignment");
    bad = angles;
    bad.grid += 2;
    KINOMTL_EXPECT(refused(input, weight, output, bad), "the RoPE grid needs F32 alignment");
}

}  // namespace

int main() {
    return kinomtl::test::run("rope", [] {
        runtime::Gpu gpu;
        check(gpu, {"video self-attention, 32 heads of 128 over 3 axes", 29, 32, 128, 3, 0, false,
                    2.0f, 61});
        check(gpu, {"audio and A/V, 32 heads of 64 over one axis, in place", 29, 32, 64, 1, 0, true,
                    2.0f, 62});
        check(gpu, {"positions strided wider than their axes", 7, 4, 64, 3, 5, false, 2.0f, 63});
        // Inputs whose mean square is about eps, so eps must enter the root.
        check(gpu, {"eps comparable to the mean square", 5, 2, 64, 1, 0, false, 1e-3f, 64});
        // The text cross-attention's queries: normalized, not rotated.
        check(gpu,
              {"no axes, normalized only, 32 heads of 128", 29, 32, 128, 0, 0, false, 2.0f, 65});
        check_refusals(gpu);
    });
}
