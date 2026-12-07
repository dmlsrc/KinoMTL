// The rank-26 feed-forward (kernels/rank26.hpp) on the GPU against CPU loops. It computes
// residual + gate * down(gelu_tanh(up(x))) within the rounding of its FP16 forms, and it rounds
// where the scheme does: a CPU emulation that sums each form in FP32 in table order and rounds it
// to FP16 matches it within what FP32 accumulation, the fast tanh and a flipped FP16 rounding of a
// hidden value can move. Rows run in chunks, the last one partial with an odd row count, whose
// missing row must read as zero although NaN follows the input; nothing writes past the output.
// Layers with biases (LTX-2.3's) and without (LTX-2.5's); a gate and a residual in place, as the
// transformer runs it, and neither; and an F32 output and residual, the transformer's F32 hidden
// states, far enough from zero that rounding either to FP16 would show.
#include "engine/models/ltx2/kernels/rank26.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <print>
#include <random>
#include <source_location>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/rank26_scheme.h"
#include "engine/layers/linear.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using test::gelu_tanh;
namespace scheme = kernels::rank26_scheme;
using layers::Linear;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;

constexpr std::int64_t kDim = 256;
constexpr std::int64_t kInner = 512;
constexpr std::int64_t kChunk = 32;
constexpr double kUnit = 1.0 / 1024.0;     // an FP16 ulp, relative: 2^-10
constexpr double kUnit32 = 1.0 / 8388608;  // an F32 ulp, relative: 2^-23
constexpr double kTiny = 1.0 / 16777216;   // 2^-24, the smallest FP16 subnormal
// The worst error of an FP32 sum relative to its terms' magnitudes: far above what any order
// reaches over these lengths, far below a wrong term.
constexpr double kSumTolerance = 1.0 / 65536.0;
constexpr std::int64_t kGuardRows = 4;
constexpr float kCanary = 1234.0f;

// A form as the kernels sum it: FP32, term by term in table order from the first nonzero term.
float signed_sum(std::span<const int> coefficients, std::span<const float> values) {
    float sum = 0.0f;
    bool started = false;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (coefficients[i] != 0) {
            const float term = coefficients[i] > 0 ? values[i] : -values[i];
            sum = started ? sum + term : term;
            started = true;
        }
    }
    return sum;
}

float round16(float value) { return static_cast<float>(static_cast<_Float16>(value)); }

// The 26 FP16 forms of B = W^T for a weight W [n_total][k_total], form p stored [N / 4][K / 4].
std::vector<float> weight_forms(const std::vector<float>& w, std::int64_t k_total,
                                std::int64_t n_total) {
    const std::int64_t kb = k_total / 4, nb = n_total / 4;
    std::vector<float> forms(static_cast<std::size_t>(scheme::kRank * nb * kb));
    for (std::int64_t n = 0; n < nb; ++n) {
        for (std::int64_t k = 0; k < kb; ++k) {
            std::array<float, scheme::kRightBlocks> blocks;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    blocks[i * 4 + j] =
                        w[static_cast<std::size_t>((j * nb + n) * k_total + i * kb + k)];
                }
            }
            for (int p = 0; p < scheme::kRank; ++p) {
                forms[static_cast<std::size_t>((p * nb + n) * kb + k)] =
                    round16(signed_sum(std::span(scheme::kV)[p], blocks));
            }
        }
    }
    return forms;
}

struct Case {
    const char* name;
    std::int64_t rows;
    bool bias;
    bool gated_residual;  // a gate and a residual in place, as the transformer runs it
    std::uint64_t seed;
    DType output = DType::f16;
};

void check_feed_forward(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                        const ltx2::Rank26FeedForward& ff, const Case& c) {
    const std::int64_t rows = c.rows, dim = kDim, inner = kInner;
    const std::int64_t db = dim / 4, ib = inner / 4;
    const std::vector<_Float16> x =
        test::normal_f16(static_cast<std::size_t>(rows * dim), 0.0f, 1.0f, c.seed);
    const std::vector<_Float16> up_w = test::normal_f16(static_cast<std::size_t>(inner * dim), 0.0f,
                                                        1.0f / std::sqrt(float(dim)), c.seed + 1);
    const std::vector<_Float16> down_w = test::normal_f16(
        static_cast<std::size_t>(dim * inner), 0.0f, 1.0f / std::sqrt(float(inner)), c.seed + 2);
    const std::vector<_Float16> up_b =
        test::normal_f16(static_cast<std::size_t>(inner), 0.0f, 0.3f, c.seed + 3);
    const std::vector<_Float16> down_b =
        test::normal_f16(static_cast<std::size_t>(dim), 0.0f, 0.3f, c.seed + 4);
    // The residual in the output's type: FP16 values, or F32 values that FP16 cannot hold.
    const bool f32 = c.output == DType::f32;
    std::vector<double> residual(static_cast<std::size_t>(rows * dim));
    {
        std::mt19937_64 residual_generator(c.seed + 5);
        std::normal_distribution<float> residual_normal(f32 ? 300.0f : 0.0f, f32 ? 30.0f : 1.0f);
        for (double& value : residual) {
            const float drawn = residual_normal(residual_generator);
            value = f32 ? double(drawn) : double(static_cast<_Float16>(drawn));
        }
    }
    std::vector<float> gate(static_cast<std::size_t>(dim));
    std::mt19937_64 generator(c.seed + 6);
    std::normal_distribution<float> normal(0.5f, 0.3f);
    for (float& value : gate) {
        value = normal(generator);
    }

    const auto upload = [&](const std::vector<_Float16>& values, const char* label) {
        Buffer buffer =
            gpu.new_buffer(values.size() * 2, Storage::shared, Residency::weights, label);
        buffer.bytes().copy_from(std::as_bytes(std::span(values)).first(values.size() * 2));
        return buffer;
    };
    Buffer up_weight = upload(up_w, "up weight");
    Buffer down_weight = upload(down_w, "down weight");
    Buffer up_bias = upload(up_b, "up bias");
    Buffer down_bias = upload(down_b, "down bias");
    // NaN rows after the input, which a chunk's missing row must not read, and a canary row after
    // the output, which nothing may write.
    std::vector<_Float16> padded = x;
    padded.resize(static_cast<std::size_t>((rows + kGuardRows) * dim),
                  static_cast<_Float16>(std::nanf("")));
    Buffer input = upload(padded, "input");
    // The output starts as the residual, with a canary row after it.
    const std::size_t output_count = static_cast<std::size_t>((rows + 1) * dim);
    Buffer output = gpu.new_buffer(output_count * runtime::dtype_size(c.output), Storage::shared,
                                   Residency::activations, "output");
    for (std::size_t i = 0; i < output_count; ++i) {
        const double value = i < residual.size() ? residual[i] : double(kCanary);
        if (f32) {
            output.bytes().store<float>(i, static_cast<float>(value));
        } else {
            output.bytes().store<_Float16>(i, static_cast<_Float16>(value));
        }
    }
    const auto result = [&](std::size_t i) {
        return f32 ? double(output.bytes().load<float>(i))
                   : double(output.bytes().load<_Float16>(i));
    };
    Buffer gate_buffer =
        gpu.new_buffer(gate.size() * 4, Storage::shared, Residency::activations, "gate");
    gate_buffer.bytes().copy_from(std::as_bytes(std::span(gate)).first(gate.size() * 4));
    const runtime::TensorView up_bias_view = runtime::view(up_bias, DType::f16, {inner});
    const runtime::TensorView down_bias_view = runtime::view(down_bias, DType::f16, {dim});
    const Linear up(gpu, kernels, runtime::view(up_weight, DType::f16, {inner, dim}),
                    c.bias ? &up_bias_view : nullptr, {Linear::Layout::nk, 1}, "up");
    const Linear down(gpu, kernels, runtime::view(down_weight, DType::f16, {dim, inner}),
                      c.bias ? &down_bias_view : nullptr, {Linear::Layout::nk_blocked, 4}, "down");
    const Signal in = Signal::in(input, DType::f16, rows, dim, 0);
    const Signal out = Signal::in(output, c.output, rows, dim, 0);
    runtime::CommandBuffer commands = gpu.begin("rank-26 feed-forward");
    up.prepare(commands);
    down.prepare(commands);
    commands.barrier();
    ff.encode(commands, up.weights(), down.weights(), in, out,
              c.gated_residual ? gate_buffer.gpu_address() : 0, c.gated_residual ? &out : nullptr);
    gpu.wait(gpu.commit(commands));

    // The emulation, chunk by chunk, with a bound on how far the GPU may differ from it, and the
    // exact dense feed-forward with its terms' magnitudes.
    std::vector<float> wu(up_w.begin(), up_w.end()), wd(down_w.begin(), down_w.end());
    const std::vector<float> vu = weight_forms(wu, dim, inner);
    const std::vector<float> vd = weight_forms(wd, inner, dim);
    std::vector<double> emulated(static_cast<std::size_t>(rows * dim));
    std::vector<double> bound(emulated.size());
    for (std::int64_t start = 0; start < rows; start += kChunk) {
        const std::int64_t m = std::min(kChunk, rows - start);
        const std::int64_t half = (m + 1) / 2;
        const auto inside = [&](int i, std::int64_t r) { return i * half + r < m; };
        // Left forms of the input rows.
        std::vector<float> uu(static_cast<std::size_t>(scheme::kRank * half * db));
        for (std::int64_t r = 0; r < half; ++r) {
            for (std::int64_t k = 0; k < db; ++k) {
                std::array<float, scheme::kLeftBlocks> blocks;
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        blocks[i * 4 + j] = inside(i, r)
                                                ? float(x[static_cast<std::size_t>(
                                                      (start + i * half + r) * dim + j * db + k)])
                                                : 0.0f;
                    }
                }
                for (int p = 0; p < scheme::kRank; ++p) {
                    uu[static_cast<std::size_t>((p * half + r) * db + k)] =
                        round16(signed_sum(std::span(scheme::kU)[p], blocks));
                }
            }
        }
        // Up's products and combine, GELU and the hidden values with their bounds.
        std::vector<float> hidden(static_cast<std::size_t>(scheme::kLeftBlocks * half * ib));
        std::vector<double> hidden_bound(hidden.size());
        for (std::int64_t r = 0; r < half; ++r) {
            for (std::int64_t n = 0; n < ib; ++n) {
                std::array<double, scheme::kRank> products, magnitudes;
                for (int p = 0; p < scheme::kRank; ++p) {
                    double sum = 0.0, magnitude = 0.0;
                    for (std::int64_t k = 0; k < db; ++k) {
                        const double term =
                            double(uu[static_cast<std::size_t>((p * half + r) * db + k)]) *
                            double(vu[static_cast<std::size_t>((p * ib + n) * db + k)]);
                        sum += term;
                        magnitude += std::fabs(term);
                    }
                    products[p] = sum;
                    magnitudes[p] = magnitude;
                }
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        double z = 0.0, magnitude = 0.0;
                        for (int p = 0; p < scheme::kRank; ++p) {
                            z += std::span(std::span(scheme::kW)[p])[j * 2 + i] * products[p];
                            magnitude += std::abs(std::span(std::span(scheme::kW)[p])[j * 2 + i]) *
                                         magnitudes[p];
                        }
                        if (c.bias) {
                            z += double(up_b[static_cast<std::size_t>(j * ib + n)]);
                        }
                        const std::size_t at =
                            static_cast<std::size_t>(((i * 4 + j) * half + r) * ib + n);
                        const double g = gelu_tanh(z);
                        hidden[at] = inside(i, r) ? round16(float(g)) : 0.0f;
                        hidden_bound[at] = inside(i, r) ? 1.2 * kSumTolerance * magnitude +
                                                              1e-5 * std::fabs(g) +
                                                              kUnit * std::fabs(hidden[at]) + kTiny
                                                        : 0.0;
                    }
                }
            }
        }
        // Down's left forms of the hidden values, products and combine.
        std::vector<float> uh(static_cast<std::size_t>(scheme::kRank * half * ib));
        std::vector<double> uh_bound(uh.size());
        for (std::int64_t r = 0; r < half; ++r) {
            for (std::int64_t k = 0; k < ib; ++k) {
                std::array<float, scheme::kLeftBlocks> blocks;
                std::array<double, scheme::kLeftBlocks> blocks_bound;
                for (int b = 0; b < scheme::kLeftBlocks; ++b) {
                    const std::size_t at = static_cast<std::size_t>((b * half + r) * ib + k);
                    blocks[b] = hidden[at];
                    blocks_bound[b] = hidden_bound[at];
                }
                for (int p = 0; p < scheme::kRank; ++p) {
                    const std::size_t at = static_cast<std::size_t>((p * half + r) * ib + k);
                    uh[at] = round16(signed_sum(std::span(scheme::kU)[p], blocks));
                    double moved = 0.0;
                    for (int b = 0; b < scheme::kLeftBlocks; ++b) {
                        moved += std::abs(std::span(std::span(scheme::kU)[p])[b]) * blocks_bound[b];
                    }
                    uh_bound[at] = moved + kUnit * std::fabs(uh[at]) + kTiny;
                }
            }
        }
        for (std::int64_t r = 0; r < half; ++r) {
            for (std::int64_t n = 0; n < db; ++n) {
                std::array<double, scheme::kRank> products, moved;
                for (int p = 0; p < scheme::kRank; ++p) {
                    double sum = 0.0, magnitude = 0.0, shift = 0.0;
                    for (std::int64_t k = 0; k < ib; ++k) {
                        const std::size_t at = static_cast<std::size_t>((p * half + r) * ib + k);
                        const double v = vd[static_cast<std::size_t>((p * db + n) * ib + k)];
                        sum += double(uh[at]) * v;
                        magnitude += std::fabs(double(uh[at]) * v);
                        shift += uh_bound[at] * std::fabs(v);
                    }
                    products[p] = sum;
                    moved[p] = shift + kSumTolerance * magnitude;
                }
                for (int i = 0; i < 2; ++i) {
                    if (!inside(i, r)) {
                        continue;
                    }
                    for (int j = 0; j < 4; ++j) {
                        double y = 0.0, error = 0.0;
                        for (int p = 0; p < scheme::kRank; ++p) {
                            y += std::span(std::span(scheme::kW)[p])[j * 2 + i] * products[p];
                            error +=
                                std::abs(std::span(std::span(scheme::kW)[p])[j * 2 + i]) * moved[p];
                        }
                        const std::int64_t column = j * db + n;
                        if (c.bias) {
                            y += double(down_b[static_cast<std::size_t>(column)]);
                        }
                        const std::size_t at =
                            static_cast<std::size_t>((start + i * half + r) * dim + column);
                        double value = y;
                        if (c.gated_residual) {
                            value =
                                residual[at] + double(gate[static_cast<std::size_t>(column)]) * y;
                            error *= std::fabs(double(gate[static_cast<std::size_t>(column)]));
                        }
                        emulated[at] = value;
                        // A unit in the last place for the output's own rounding, FP16's or
                        // F32's, and F32's for the sum with the residual.
                        bound[at] =
                            error + (f32 ? 2.0 * kUnit32 : kUnit) * std::fabs(value) + kTiny;
                    }
                }
            }
        }
    }

    // The dense feed-forward in double, and the scale of its terms.
    std::vector<double> dense(emulated.size()), dense_scale(emulated.size());
    for (std::int64_t u = 0; u < rows; ++u) {
        std::vector<double> h(static_cast<std::size_t>(inner)), h_scale(h.size());
        for (std::int64_t n = 0; n < inner; ++n) {
            double sum = c.bias ? double(up_b[static_cast<std::size_t>(n)]) : 0.0, terms = 0.0;
            for (std::int64_t k = 0; k < dim; ++k) {
                const double term = double(x[static_cast<std::size_t>(u * dim + k)]) *
                                    double(wu[static_cast<std::size_t>(n * dim + k)]);
                sum += term;
                terms += std::fabs(term);
            }
            h[static_cast<std::size_t>(n)] = gelu_tanh(sum);
            h_scale[static_cast<std::size_t>(n)] = terms + std::fabs(sum);
        }
        for (std::int64_t n = 0; n < dim; ++n) {
            double sum = c.bias ? double(down_b[static_cast<std::size_t>(n)]) : 0.0, terms = 0.0;
            for (std::int64_t k = 0; k < inner; ++k) {
                const double w = wd[static_cast<std::size_t>(n * inner + k)];
                sum += w * h[static_cast<std::size_t>(k)];
                terms += std::fabs(w) * h_scale[static_cast<std::size_t>(k)];
            }
            const std::size_t at = static_cast<std::size_t>(u * dim + n);
            const double factor =
                c.gated_residual ? double(gate[static_cast<std::size_t>(n)]) : 1.0;
            dense[at] = (c.gated_residual ? residual[at] : 0.0) + factor * sum;
            dense_scale[at] = std::fabs(factor) * terms + std::fabs(dense[at]);
        }
    }

    double worst_emulated = 0.0, worst_dense = 0.0;
    std::size_t worst_at = 0;
    bool finite = true;
    for (std::size_t i = 0; i < emulated.size(); ++i) {
        const double got = result(i);
        finite = finite && std::isfinite(got);
        const double emulated_share = std::fabs(got - emulated[i]) / bound[i];
        if (emulated_share > worst_emulated) {
            worst_emulated = emulated_share;
            worst_at = i;
        }
        // The forms' FP16 rounding, at most a few units in the last place of the terms' scale.
        worst_dense = std::max(worst_dense, std::fabs(got - dense[i]) / (dense_scale[i] / 64.0));
    }
    bool canary = true;
    for (std::int64_t n = 0; n < dim; ++n) {
        canary = canary && result(static_cast<std::size_t>(rows * dim + n)) == double(kCanary);
    }
    std::print(
        "{}: worst {:.3g} of the emulation's bound (element {:d}), {:.3g} of the dense bound\n",
        c.name, worst_emulated, worst_at, worst_dense);
    KINOMTL_EXPECT(canary, std::string(c.name) + ": a write landed past the output");
    KINOMTL_EXPECT(finite, std::string(c.name) + ": an output is not finite");
    KINOMTL_EXPECT(worst_emulated <= 1.0,
                   std::string(c.name) + ": element " + std::to_string(worst_at) + " is " +
                       std::to_string(result(worst_at)) + ", the emulation " +
                       std::to_string(emulated[worst_at]) + " within " +
                       std::to_string(bound[worst_at]));
    KINOMTL_EXPECT(worst_dense <= 1.0,
                   std::string(c.name) + ": the output strays from the dense feed-forward");
}

template <class Body>
void expect_refusal(const char* behavior, const Body& body,
                    std::source_location where = std::source_location::current()) {
    test::expect_refused(body, std::string("rank-26: ") + behavior, {}, where);
}

void check_refusals(runtime::Gpu& gpu, const kernels::ProductKernels& kernels) {
    constexpr std::int64_t dim = 128, inner = 256, rows = 2;
    const auto storage = [&](std::size_t bytes) {
        return gpu.new_buffer(bytes, Storage::gpu_only, Residency::activations, "refusal proof");
    };
    const Buffer source = storage(dim * inner * 2);
    const auto up_view = runtime::view(source, DType::f16, {inner, dim});
    const Linear up(gpu, kernels, up_view, nullptr, {Linear::Layout::nk, 1}, "up");
    const Linear down(gpu, kernels, runtime::view(source, DType::f16, {dim, inner}), nullptr,
                      {Linear::Layout::nk_blocked, 4}, "down");
    const Linear short_up(gpu, kernels, runtime::view(source, DType::f16, {inner, dim / 2}),
                          nullptr, {Linear::Layout::nk, 1}, "short up");
    const Linear short_down(gpu, kernels, runtime::view(source, DType::f16, {dim, inner / 2}),
                            nullptr, {Linear::Layout::nk_blocked, 4}, "short down");
    kernels::WeightLayout layout;
    layout.depth = inner;
    layout.columns = dim;
    layout.stride_n = 1;
    layout.stride_k = dim;
    layout.slot_taps = {0};
    layout.transposed = true;
    const kernels::ProductWeights f32_up(gpu, kernels, up_view, layout, DType::f32, nullptr,
                                         "F32 up");
    const Buffer input = storage(rows * dim * 2 + 16);
    const Buffer output = storage(rows * dim * 4 + 16);
    const Buffer gate = storage(dim * 4 + 16);
    const Signal x = Signal::in(input, DType::f16, rows, dim);
    for (const DType dtype : {DType::f16, DType::f32}) {
        const ltx2::Rank26FeedForward ff(gpu, kernels, dim, inner, rows, dtype);
        const Signal y = Signal::in(output, dtype, rows, dim);
        const auto encode = [&](const kernels::LinearWeights& u, const kernels::LinearWeights& d,
                                const Signal& in, const Signal& out, std::uint64_t g = 0,
                                const Signal* residual = nullptr) {
            // These real owners remain alive, but their weights need not be prepared: even a
            // mistakenly accepted malformed call is abandoned, never committed or read back.
            runtime::CommandBuffer commands = gpu.begin("rank-26 refusal");
            ff.encode(commands, u, d, in, out, g, residual);
        };
        encode(up.weights(), down.weights(), x, y, gate.gpu_address(), &y);
        Signal bad_input = x;
        bad_input.address += 2;
        expect_refusal("scalar-only input alignment",
                       [&] { encode(up.weights(), down.weights(), bad_input, y); });
        bad_input = x;
        bad_input.address = 0;
        expect_refusal("nonempty input at a null address",
                       [&] { encode(up.weights(), down.weights(), bad_input, y); });
        Signal bad_output = y;
        bad_output.address += runtime::dtype_size(dtype);
        expect_refusal("scalar-only output alignment",
                       [&] { encode(up.weights(), down.weights(), x, bad_output); });
        expect_refusal("scalar-only residual alignment", [&] {
            encode(up.weights(), down.weights(), x, y, gate.gpu_address(), &bad_output);
        });
        expect_refusal("scalar-only gate alignment", [&] {
            encode(up.weights(), down.weights(), x, y, gate.gpu_address() + 4, &y);
        });
        bad_output = y;
        bad_output.address = 0;
        expect_refusal("nonempty output at a null address",
                       [&] { encode(up.weights(), down.weights(), x, bad_output); });
        expect_refusal("nonempty residual at a null address", [&] {
            encode(up.weights(), down.weights(), x, y, gate.gpu_address(), &bad_output);
        });
        bad_output = y;
        bad_output.address = x.address;
        expect_refusal("an output aliased to the input",
                       [&] { encode(up.weights(), down.weights(), x, bad_output); });
        Signal negative = x;
        negative.length = -1;
        bad_output = y;
        bad_output.length = -1;
        expect_refusal("negative row metadata",
                       [&] { encode(up.weights(), down.weights(), negative, bad_output); });
        negative.length = 0;
        bad_output.length = 0;
        encode(up.weights(), down.weights(), negative, bad_output);
        if (dtype == DType::f16) {
            kernels::LinearWeights wrong_up = up.weights();
            wrong_up.storage = short_up.weights().storage;
            expect_refusal("prepared up storage narrower than its declared width",
                           [&] { encode(wrong_up, down.weights(), x, y); });
            kernels::LinearWeights wrong_down = down.weights();
            wrong_down.storage = short_down.weights().storage;
            expect_refusal("prepared down blocks narrower than their declared width",
                           [&] { encode(up.weights(), wrong_down, x, y); });
            wrong_up.storage = &f32_up;
            expect_refusal("F32 prepared storage declared as F16",
                           [&] { encode(wrong_up, down.weights(), x, y); });
        }
    }
    expect_refusal("an unsupported feature width", [&] {
        const ltx2::Rank26FeedForward unsupported(gpu, kernels, dim + 1, inner, rows);
    });
    expect_refusal("an odd scratch chunk",
                   [&] { const ltx2::Rank26FeedForward odd(gpu, kernels, dim, inner, 3); });
}

}  // namespace

int main() {
    return kinomtl::test::run("rank26", [] {
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        const ltx2::Rank26FeedForward ff(gpu, kernels, kDim, kInner, kChunk);
        check_feed_forward(gpu, kernels, ff,
                           {"69 rows, no biases, gate and residual in place", 69, false, true, 11});
        check_feed_forward(gpu, kernels, ff,
                           {"69 rows, biases, gate and residual in place", 69, true, true, 21});
        check_feed_forward(gpu, kernels, ff, {"one chunk, biases, plain", kChunk, true, false, 31});
        check_feed_forward(gpu, kernels, ff, {"one row, no biases, plain", 1, false, false, 41});
        const ltx2::Rank26FeedForward ff32(gpu, kernels, kDim, kInner, kChunk, DType::f32);
        check_feed_forward(
            gpu, kernels, ff32,
            {"69 rows, biases, F32 gate and residual in place", 69, true, true, 51, DType::f32});
        check_feed_forward(gpu, kernels, ff32,
                           {"one chunk, F32 output, plain", kChunk, false, false, 61, DType::f32});
        check_refusals(gpu, kernels);
    });
}
