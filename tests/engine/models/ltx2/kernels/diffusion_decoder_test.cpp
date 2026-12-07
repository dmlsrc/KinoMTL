// The LTX diffusion video decoder's kernels against references in double with the passes'
// rounding points modeled.
//
// The Q/K pass at every width the decoder's attention uses (256 to 2048, 4 to 32 heads), with both
// weight layouts, grids of odd sides whose tokens fill whole 32-token tiles or leave the last one
// part empty or are fewer than one tile, positions far along each axis, and input and output rows
// with strides of their own, the query and key interleaved in one buffer or with strides that
// differ: each output is the chain
// in double from the exact product, rounded to FP16 with its bias; normalized over its head with
// the norm weight and eps and rounded; for a query scaled by 1/8 and rounded; and rotated by its
// token's frame, row and column, channels [0, 16), [16, 40) and [40, 64), adjacent channels a pair,
// and rounded. At least 98% of the outputs are that chain's bits; every output lies within the
// oracle contract and within three FP16 steps of its pair's scale: where an FP32 sum falls on the
// other side of a rounding boundary, a step in each of the pair's values and one in the output's
// rounding. A weight, norm, grid, table or output that does not fit is refused.
//
// Context sharpening, c + amount (c - blur(c)) with blur the Gaussian of each frame and channel
// over rows and columns, indices clamped to the frame: at the default radius of 2 pixels (sigma
// 0.5 cells, taps reaching 2), the largest of 8 (sigma 2, reaching 6) on frames narrower than the
// taps, the smallest reach at the final stage's 256 channels with threads walking short segments
// of rows, a column one cell wide and a frame one row high: each output is the result in double
// rounded once, or within the FP32 sums' error of it, at least 99% the former. With amount 0 every
// output is its input, bit for bit. The taps are normalized and reach max(1, ceil(3 sigma)); a
// sigma that is not positive or reaches past 6 cells is refused, as are views that do not fit.
#include "engine/models/ltx2/kernels/diffusion_decoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <print>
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
#include "tests/support/oracle_contract.hpp"
#include "tests/support/parallel.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;
using test::fp16;

struct QkCase {
    const char* name;
    std::int64_t width;
    ltx2::TokenGrid grid;
    layers::Linear::Layout layout;
    std::int64_t input_stride;  // 0: the width
    bool interleaved;           // query and key in one buffer, rows of both
    std::uint64_t seed;
    bool dense_key = false;  // the key's rows packed, the query's not: strides read at run time
};

// The rotation's angle for channel pair `c` (its even channel) of a token at (t, h, w).
double angle(std::int64_t c, std::int64_t t, std::int64_t h, std::int64_t w) {
    const auto axis = [&](std::int64_t position, std::int64_t pair, double channels) {
        return static_cast<double>(position) *
               std::pow(10000.0, -2.0 * static_cast<double>(pair) / channels);
    };
    if (c < 16) {
        return axis(t, c / 2, 16.0);
    }
    if (c < 40) {
        return axis(h, (c - 16) / 2, 24.0);
    }
    return axis(w, (c - 40) / 2, 24.0);
}

void check_qk(runtime::Gpu& gpu, const kernels::ProductKernels& products,
              const ltx2::DiffusionQk& pass, const QkCase& c) {
    const std::int64_t width = c.width, heads = width / 64;
    const std::int64_t rows = c.grid[0] * c.grid[1] * c.grid[2];
    const std::int64_t input_stride = c.input_stride != 0 ? c.input_stride : width;
    // The checkpoint's qkv weight [3 width, width] and bias, BF16; Q and K are its first rows.
    const test::Stored weight =
        test::normal_values(static_cast<std::size_t>(3 * width * width),
                            1.0f / std::sqrt(static_cast<float>(width)), DType::bf16, c.seed);
    const test::Stored bias =
        test::normal_values(static_cast<std::size_t>(3 * width), 0.1f, DType::bf16, c.seed + 1);
    const std::vector<_Float16> norms = test::normal_f16(128, 1.0f, 0.2f, c.seed + 2);
    const std::vector<_Float16> x_values =
        test::normal_f16(static_cast<std::size_t>(rows * input_stride), 0.0f, 1.0f, c.seed + 3);
    // The weight as the layer keeps it, in FP16.
    std::vector<double> kept(weight.values.size());
    std::ranges::transform(weight.values, kept.begin(), [](double value) { return fp16(value); });
    const Buffer weight_buffer = test::upload(gpu, weight.bits, "qkv weight");
    const Buffer bias_buffer = test::upload(gpu, bias.bits, "qkv bias");
    const Buffer norm_buffer = test::upload(gpu, norms, "q and k norms");
    const Buffer x_buffer = test::upload(gpu, x_values, "qk input");
    const TensorView qk_weight = runtime::view(weight_buffer, DType::bf16, {2 * width, width});
    const TensorView qk_bias = runtime::view(bias_buffer, DType::bf16, {2 * width});
    const layers::Linear linear(gpu, products, qk_weight, &qk_bias, {.layout = c.layout}, "qk");
    const ltx2::DiffusionRotary rotary(gpu, c.grid[0], c.grid[1], c.grid[2]);

    // Outputs: their own buffers, rows a little apart, or one buffer of [query | key] rows.
    const std::int64_t out_stride = c.interleaved ? 2 * width : width + 64;
    const std::int64_t key_stride = c.dense_key ? width : out_stride;
    const auto out_count = static_cast<std::size_t>(rows * out_stride);
    const Buffer query_buffer = test::nan_buffer(gpu, out_count, "query");
    const Buffer key_buffer = c.interleaved ? Buffer() : test::nan_buffer(gpu, out_count, "key");
    const Buffer& key_home = c.interleaved ? query_buffer : key_buffer;
    const auto rows_view = [&](const Buffer& buffer, std::int64_t stride, std::size_t offset) {
        TensorView view = runtime::view(buffer, DType::f16, {rows, width}, offset);
        view.strides[0] = stride;
        return view;
    };
    const TensorView input = rows_view(x_buffer, input_stride, 0);
    const TensorView query = rows_view(query_buffer, out_stride, 0);
    const TensorView key =
        rows_view(key_home, key_stride, c.interleaved ? static_cast<std::size_t>(width) * 2 : 0);
    runtime::CommandBuffer commands = gpu.begin(std::string("diffusion qk test: ") + c.name);
    linear.prepare(commands);
    pass.encode(commands, input, linear.weights(), runtime::view(norm_buffer, DType::f16, {64}),
                runtime::view(norm_buffer, DType::f16, {64}, 128), rotary, c.grid, query, key);
    gpu.wait(gpu.commit(commands));

    // The chain in double, for each row, head and output.
    const auto count = static_cast<std::size_t>(rows * 2 * width);
    std::vector<double> expected(count), got(count), scale(count);
    test::parallel_for(static_cast<std::size_t>(rows), [&](std::size_t r) {
        const auto row = static_cast<std::int64_t>(r);
        const std::int64_t t = row / (c.grid[1] * c.grid[2]);
        const std::int64_t h = (row / c.grid[2]) % c.grid[1];
        const std::int64_t w = row % c.grid[2];
        for (int is_key = 0; is_key < 2; ++is_key) {
            const Buffer& home = is_key != 0 ? key_home : query_buffer;
            const std::size_t home_offset = is_key != 0 && c.interleaved ? width : 0;
            for (std::int64_t head = 0; head < heads; ++head) {
                std::array<double, 64> pre{}, normalized{};
                double squares = 0.0;
                for (std::int64_t ch = 0; ch < 64; ++ch) {
                    const std::int64_t out = is_key * width + head * 64 + ch;
                    double sum = 0.0;
                    for (std::int64_t k = 0; k < width; ++k) {
                        sum += static_cast<double>(
                                   x_values[static_cast<std::size_t>(row * input_stride + k)]) *
                               kept[static_cast<std::size_t>(out * width + k)];
                    }
                    pre[ch] = fp16(sum + bias.values[static_cast<std::size_t>(out)]);
                    squares += pre[ch] * pre[ch];
                }
                const double inverse = 1.0 / std::sqrt(squares / 64.0 + 1e-6);
                for (std::int64_t ch = 0; ch < 64; ++ch) {
                    const double weight_value =
                        static_cast<double>(norms[static_cast<std::size_t>(is_key * 64 + ch)]);
                    normalized[ch] = fp16(pre[ch] * inverse * weight_value);
                    if (is_key == 0) {
                        normalized[ch] = fp16(normalized[ch] * 0.125);
                    }
                }
                for (std::int64_t ch = 0; ch < 64; ch += 2) {
                    const double a = angle(ch, t, h, w);
                    const double e = normalized[ch], o = normalized[ch + 1];
                    const std::array<double, 2> rotated = {fp16(e * std::cos(a) - o * std::sin(a)),
                                                           fp16(e * std::sin(a) + o * std::cos(a))};
                    for (int i = 0; i < 2; ++i) {
                        const auto at = static_cast<std::size_t>(row * 2 * width + is_key * width +
                                                                 head * 64 + ch + i);
                        expected[at] = rotated[static_cast<std::size_t>(i)];
                        scale[at] = std::max(std::fabs(e), std::fabs(o));
                        const std::int64_t stride = is_key != 0 ? key_stride : out_stride;
                        got[at] = static_cast<double>(home.bytes().load<_Float16>(
                            static_cast<std::size_t>(row * stride) + home_offset +
                            static_cast<std::size_t>(head * 64 + ch + i)));
                    }
                }
            }
        }
    });
    std::size_t exact = 0;
    test::BoundAgreement agreement;
    for (std::size_t i = 0; i < count; ++i) {
        exact += got[i] == expected[i];
        agreement.add(i, got[i], expected[i], 3.0 * 2.0 * test::fp16_half_spacing(scale[i]));
    }
    std::print("{}: {:d} of {:d} outputs the chain's bits\n", c.name, exact, count);
    test::expect_agreement(agreement, c.name);
    test::expect_contract(got, expected, c.name);
    KINOMTL_EXPECT(exact * 100 >= count * 98,
                   std::string(c.name) + ": at least 98% of the outputs are the chain's bits");
    if (c.interleaved) {
        return;
    }
    // Nothing past a row's width is written.
    bool untouched = true;
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t n = width; n < out_stride; ++n) {
            const auto at = static_cast<std::size_t>(row * out_stride + n);
            untouched = untouched &&
                        std::isnan(static_cast<double>(query_buffer.bytes().load<_Float16>(at)));
        }
        for (std::int64_t n = width; n < key_stride; ++n) {
            const auto at = static_cast<std::size_t>(row * key_stride + n);
            untouched =
                untouched && std::isnan(static_cast<double>(key_buffer.bytes().load<_Float16>(at)));
        }
    }
    KINOMTL_EXPECT(untouched, std::string(c.name) + ": the gaps between rows are not written");
}

void check_qk_refusals(runtime::Gpu& gpu, const kernels::ProductKernels& products,
                       const ltx2::DiffusionQk& pass) {
    constexpr std::int64_t kWidth = 128, kRows = 24;
    const Buffer weights = gpu.new_buffer(3 * kWidth * kWidth * 2, runtime::Storage::gpu_only,
                                          runtime::Residency::weights, "refusal weights");
    const Buffer storage = gpu.new_buffer(8 * kRows * kWidth * 2, runtime::Storage::gpu_only,
                                          runtime::Residency::activations, "refusal storage");
    const TensorView bias = runtime::view(weights, DType::f16, {2 * kWidth});
    const layers::Linear qk(gpu, products, runtime::view(weights, DType::f16, {2 * kWidth, kWidth}),
                            &bias, {}, "qk");
    const layers::Linear wide(gpu, products,
                              runtime::view(weights, DType::f16, {3 * kWidth, kWidth}), nullptr, {},
                              "qkv");
    const layers::Linear no_bias(
        gpu, products, runtime::view(weights, DType::f16, {2 * kWidth, kWidth}), nullptr, {}, "q");
    const ltx2::DiffusionRotary rotary(gpu, 2, 3, 4);
    const auto rows_at = [&](std::size_t block) {
        return runtime::view(storage, DType::f16, {kRows, kWidth},
                             block * static_cast<std::size_t>(kRows * kWidth) * 2);
    };
    const TensorView norm = runtime::view(weights, DType::f16, {64});
    const ltx2::TokenGrid grid{2, 3, 4};
    const auto refused = [&](const auto& encode, std::string_view saying) {
        test::expect_refused(
            [&] {
                runtime::CommandBuffer commands = gpu.begin("qk refusal");
                encode(commands);
            },
            "a Q/K pass that does not fit", saying);
    };
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), qk.weights(), norm, norm, rotary, {2, 3, 5},
                        rows_at(1), rows_at(2));
        },
        "does not hold 24 rows");
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), qk.weights(), norm, norm,
                        ltx2::DiffusionRotary(gpu, 2, 3, 3), grid, rows_at(1), rows_at(2));
        },
        "do not cover the grid");
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), qk.weights(), norm, norm, rotary, grid, rows_at(0),
                        rows_at(2));
        },
        "must not overlap");
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), qk.weights(), norm, norm, rotary, grid, rows_at(1),
                        rows_at(1));
        },
        "must not overlap");
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), wide.weights(), norm, norm, rotary, grid, rows_at(1),
                        rows_at(2));
        },
        "must map 128 inputs to 256 outputs with biases");
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), no_bias.weights(), norm, norm, rotary, grid,
                        rows_at(1), rows_at(2));
        },
        "with biases");
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), qk.weights(),
                        runtime::view(weights, DType::f16, {32}), norm, rotary, grid, rows_at(1),
                        rows_at(2));
        },
        "a head's norm weight must be dense F16 [64]");
    TensorView narrow = rows_at(1);
    narrow.strides[0] = kWidth - 1;
    refused(
        [&](auto& commands) {
            pass.encode(commands, rows_at(0), qk.weights(), norm, norm, rotary, grid, narrow,
                        rows_at(2));
        },
        "at least a row apart");
    refused(
        [&](auto& commands) {
            pass.encode(commands, runtime::view(storage, DType::f16, {kRows, 96}), qk.weights(),
                        norm, norm, rotary, grid, rows_at(1), rows_at(2));
        },
        "whole heads of 64");
}

struct SharpenCase {
    const char* name;
    ltx2::TokenGrid grid;
    std::int64_t channels;
    double sigma;
    float amount;
    std::int64_t segment_rows;
    std::uint64_t seed;
};

void check_sharpen(runtime::Gpu& gpu, const ltx2::ContextSharpening& sharpening,
                   const SharpenCase& c) {
    const auto [frames, height, width] = c.grid;
    const std::int64_t tokens = frames * height * width;
    const auto count = static_cast<std::size_t>(tokens * c.channels);
    const std::vector<_Float16> context = test::normal_f16(count, 0.0f, 2.0f, c.seed);
    const Buffer input = test::upload(gpu, context, "context");
    const Buffer output = test::nan_buffer(gpu, count, "sharpened");
    runtime::CommandBuffer commands = gpu.begin(std::string("sharpening test: ") + c.name);
    sharpening.encode(commands, runtime::view(input, DType::f16, {tokens, c.channels}), c.grid,
                      runtime::view(output, DType::f16, {tokens, c.channels}), c.sigma, c.amount,
                      c.segment_rows);
    gpu.wait(gpu.commit(commands));
    const std::vector<float> taps = ltx2::ContextSharpening::taps(c.sigma);
    const auto reach = static_cast<std::int64_t>(taps.size() / 2);
    const auto value = [&](std::int64_t f, std::int64_t y, std::int64_t x, std::int64_t ch) {
        y = std::clamp<std::int64_t>(y, 0, height - 1);
        x = std::clamp<std::int64_t>(x, 0, width - 1);
        return static_cast<double>(
            context[static_cast<std::size_t>(((f * height + y) * width + x) * c.channels + ch)]);
    };
    std::vector<double> expected(count), bound(count);
    test::parallel_for(static_cast<std::size_t>(frames * height), [&](std::size_t fy) {
        const auto f = static_cast<std::int64_t>(fy) / height;
        const auto y = static_cast<std::int64_t>(fy) % height;
        for (std::int64_t x = 0; x < width; ++x) {
            for (std::int64_t ch = 0; ch < c.channels; ++ch) {
                double blurred = 0.0, magnitude = 0.0;
                for (std::int64_t dy = -reach; dy <= reach; ++dy) {
                    for (std::int64_t dx = -reach; dx <= reach; ++dx) {
                        const double weight =
                            static_cast<double>(taps[static_cast<std::size_t>(dy + reach)]) *
                            static_cast<double>(taps[static_cast<std::size_t>(dx + reach)]);
                        blurred += weight * value(f, y + dy, x + dx, ch);
                        magnitude += weight * std::fabs(value(f, y + dy, x + dx, ch));
                    }
                }
                const double center = value(f, y, x, ch);
                const double exact = center + static_cast<double>(c.amount) * (center - blurred);
                const auto at =
                    static_cast<std::size_t>(((f * height + y) * width + x) * c.channels + ch);
                expected[at] = exact;
                // FP32 sums of the taps, then the difference and the factor.
                bound[at] = test::kFp16Tolerance * test::fp16_half_spacing(exact) +
                            8e-7 * (1.0 + std::fabs(c.amount)) * (std::fabs(center) + magnitude);
            }
        }
    });
    std::size_t exact = 0;
    bool identity = true;
    test::BoundAgreement agreement;
    for (std::size_t i = 0; i < count; ++i) {
        const auto got = static_cast<double>(output.bytes().load<_Float16>(i));
        exact += got == fp16(expected[i]);
        identity = identity && got == static_cast<double>(context[i]);
        agreement.add(i, got, expected[i], bound[i]);
    }
    std::print("{}: {:d} of {:d} outputs the exact result rounded\n", c.name, exact, count);
    test::expect_agreement(agreement, c.name);
    KINOMTL_EXPECT(exact * 100 >= count * 99,
                   std::string(c.name) +
                       ": at least 99% of the outputs are the exact result "
                       "rounded");
    if (c.amount == 0.0f) {
        KINOMTL_EXPECT(identity, std::string(c.name) + ": with amount 0 every output is its input");
    }
}

void check_sharpen_refusals(runtime::Gpu& gpu, const ltx2::ContextSharpening& sharpening) {
    const std::vector<float> narrow = ltx2::ContextSharpening::taps(0.25);
    const std::vector<float> wide = ltx2::ContextSharpening::taps(2.0);
    double sum = 0.0;
    for (const float tap : wide) {
        sum += tap;
    }
    KINOMTL_EXPECT(narrow.size() == 3 && ltx2::ContextSharpening::taps(0.5).size() == 5 &&
                       wide.size() == 13 && std::fabs(sum - 1.0) < 1e-6 && wide[6] > wide[5] &&
                       wide[5] == wide[7],
                   "the taps reach max(1, ceil(3 sigma)), symmetric and normalized");
    for (const double sigma : {0.0, -1.0, 2.01, std::nan("")}) {
        test::expect_refused([&] { ltx2::ContextSharpening::taps(sigma); },
                             "a sigma of " + std::to_string(sigma));
    }
    const Buffer storage = gpu.new_buffer(4096, runtime::Storage::gpu_only,
                                          runtime::Residency::activations, "sharpen refusals");
    const auto encode = [&](const TensorView& in, const ltx2::TokenGrid& grid,
                            const TensorView& out) {
        runtime::CommandBuffer commands = gpu.begin("sharpening refusal");
        sharpening.encode(commands, in, grid, out, 0.5, 1.0f);
    };
    const TensorView rows = runtime::view(storage, DType::f16, {12, 8});
    const TensorView apart = runtime::view(storage, DType::f16, {12, 8}, 2048);
    test::expect_refused([&] { encode(rows, {2, 3, 3}, apart); }, "a grid that is not the rows",
                         "does not hold 12 tokens");
    test::expect_refused([&] { encode(rows, {2, 2, 3}, rows); }, "an output over its input",
                         "must not overlap");
    test::expect_refused(
        [&] {
            encode(runtime::view(storage, DType::f16, {12, 6}), {2, 2, 3},
                   runtime::view(storage, DType::f16, {12, 6}, 2048));
        },
        "channels that are not whole 4-channel vectors", "a multiple of 4");
}

}  // namespace

int main() {
    return test::run("diffusion_decoder", [] {
        runtime::Gpu gpu;
        const kernels::ProductKernels products(gpu);
        const ltx2::DiffusionQk pass(gpu);
        using Layout = layers::Linear::Layout;
        // Stage 5: four heads; 105 tokens, three whole tiles and a part-empty one.
        check_qk(gpu, products, pass,
                 {"Q/K, 256 wide, 3x5x7, nk", 256, {3, 5, 7}, Layout::nk, 0, false, 11});
        // One whole tile, the kn layout, input rows 8 apart past the width, and the query and key
        // interleaved in rows of both.
        check_qk(gpu, products, pass,
                 {"Q/K, 256 wide, 2x4x4, kn, strided, interleaved",
                  256,
                  {2, 4, 4},
                  Layout::kn,
                  264,
                  true,
                  12});
        // Positions far along the columns, and along the frames.
        check_qk(gpu, products, pass,
                 {"Q/K, 256 wide, 1x2x120, nk", 256, {1, 2, 120}, Layout::nk, 0, false, 13});
        check_qk(gpu, products, pass,
                 {"Q/K, 256 wide, 33x1x3, kn", 256, {33, 1, 3}, Layout::kn, 0, false, 14});
        // Stages 3 and 4, stage 2 and stage 1: 8, 16 and 32 heads; the last fewer than one tile.
        check_qk(gpu, products, pass,
                 {"Q/K, 512 wide, 1x7x9, nk", 512, {1, 7, 9}, Layout::nk, 0, false, 15});
        check_qk(gpu, products, pass,
                 {"Q/K, 1024 wide, 2x3x6, kn, a packed key",
                  1024,
                  {2, 3, 6},
                  Layout::kn,
                  0,
                  false,
                  16,
                  true});
        check_qk(gpu, products, pass,
                 {"Q/K, 2048 wide, 2x3x5, nk", 2048, {2, 3, 5}, Layout::nk, 0, false, 17});
        check_qk_refusals(gpu, products, pass);

        const ltx2::ContextSharpening sharpening(gpu);
        check_sharpen(gpu, sharpening,
                      {"sharpening, 2 pixels, amount 1", {3, 9, 11}, 8, 0.5, 1.0f, 0, 21});
        check_sharpen(gpu, sharpening,
                      {"sharpening, 8 pixels, frames narrower than the taps, amount 3",
                       {2, 5, 7},
                       4,
                       2.0,
                       3.0f,
                       0,
                       22});
        check_sharpen(gpu, sharpening,
                      {"sharpening, 1 pixel, 256 channels, 4-row segments, amount 10",
                       {2, 13, 6},
                       256,
                       0.25,
                       10.0f,
                       4,
                       23});
        check_sharpen(gpu, sharpening,
                      {"sharpening, a one-cell column, amount 0", {3, 7, 1}, 4, 0.5, 0.0f, 0, 24});
        check_sharpen(gpu, sharpening,
                      {"sharpening, one-row frames, amount 2", {5, 1, 9}, 4, 1.0, 2.0f, 0, 25});
        check_sharpen_refusals(gpu, sharpening);
    });
}
