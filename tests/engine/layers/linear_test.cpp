// The linear layer (layers/linear.hpp) on the GPU against CPU loops in double: a BF16 [out, in]
// weight and its bias as a checkpoint stores them, rearranged into each layout, kn, nk and
// nk_blocked, with tanh GELU or SiLU, gates and a residual in place, whose products give the same
// bits with the layer's widths compiled in as read at run time; F32 weights from F16 and F32
// inputs, beyond what FP16 storage holds; a layer rebound to another weight, as a streamed
// transformer rebinds one block's storage; outputs placed by the product's store as a
// depth-to-space or an unpatchify places them, the bits of the layer's rows rearranged; and
// refusals of input blocks that do not divide its input, blocks outside nk_blocked, an F16 output
// from F32 weights, and rebinds that do not fit. A layer builds a call's pipeline ahead of its
// encode from any thread: one pipeline for each kind of call, whatever addresses it names, and
// the same one from its widths and options before any layer is bound.
#include "engine/layers/linear.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/kernels/winograd.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/kernels/product_signals.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using namespace kinomtl::test;
using kernels::ProductKernels;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using runtime::TensorView;

// The Linear layer: a BF16 [out, in] weight and its bias as a checkpoint stores them, rearranged
// into each layout, through the epilogues the transformer uses.
struct LinearLayerCase {
    const char* name;
    std::int64_t rows;
    std::int64_t in;
    std::int64_t out;
    layers::Linear::Layout layout;
    int blocks;
    bool bias;
    bool gelu;
    int gate;  // 0: none; 1: one row of factors for all output rows; 2: one row per output row
    bool residual;
    std::uint64_t seed;
    bool silu = false;
};

void check_linear_layer(runtime::Gpu& gpu, const ProductKernels& kernels,
                        const LinearLayerCase& c) {
    const HostSignal input = make_signal(gpu, DType::f16, c.rows, c.in, 0, 1.0f, c.seed);
    const Weight weight =
        make_weight(gpu, static_cast<std::size_t>(c.out * c.in),
                    1.0f / std::sqrt(static_cast<float>(c.in)), DType::f16, c.seed + 1);
    const Weight bias =
        make_weight(gpu, static_cast<std::size_t>(c.out), 0.3f, DType::f32, c.seed + 2);
    const TensorView weight_view = runtime::view(weight.buffer, DType::bf16, {c.out, c.in});
    const TensorView bias_view = runtime::view(bias.buffer, DType::bf16, {c.out});
    const layers::Linear linear(gpu, kernels, weight_view, c.bias ? &bias_view : nullptr,
                                {c.layout, c.blocks}, c.name);
    layers::Linear::Options run_time_widths{c.layout, c.blocks};
    run_time_widths.fixed_widths = false;
    const layers::Linear run_time(gpu, kernels, weight_view, c.bias ? &bias_view : nullptr,
                                  run_time_widths, c.name);
    const std::int64_t gate_rows = c.gate == 2 ? c.rows : 1;
    Buffer gate = gpu.new_buffer(static_cast<std::size_t>(gate_rows * c.out) * 4, Storage::shared,
                                 Residency::activations, "gate");
    std::mt19937_64 generator(c.seed + 3);
    std::normal_distribution<float> small(0.0f, 0.3f);
    for (std::int64_t i = 0; i < gate_rows * c.out; ++i) {
        gate.bytes().store<float>(i, small(generator));
    }
    HostSignal output = make_signal(gpu, DType::f16, c.rows, c.out, 0, 1.0f, 0, true);
    HostSignal run_time_output = make_signal(gpu, DType::f16, c.rows, c.out, 0, 1.0f, 0, true);
    if (c.residual) {
        fill_rows(output, 1.0f, c.seed + 4);
        fill_rows(run_time_output, 1.0f, c.seed + 4);
    }
    const std::vector<double> residual = output.values;
    layers::LinearEpilogue epilogue;
    epilogue.gelu = c.gelu;
    epilogue.silu = c.silu;
    epilogue.gate = c.gate != 0 ? gate.gpu_address() : 0;
    epilogue.gate_row_stride = c.gate == 2 ? c.out : 0;
    epilogue.residual = c.residual ? &output.signal : nullptr;
    layers::LinearEpilogue run_time_epilogue = epilogue;
    run_time_epilogue.residual = c.residual ? &run_time_output.signal : nullptr;
    runtime::CommandBuffer commands = gpu.begin("linear layer");
    linear.prepare(commands);
    run_time.prepare(commands);
    linear.encode(kernels, commands, input.signal, output.signal, epilogue);
    run_time.encode(kernels, commands, input.signal, run_time_output.signal, run_time_epilogue);
    gpu.wait(gpu.commit(commands));
    KINOMTL_EXPECT(std::ranges::equal(output.buffer.bytes().read().first(
                                          static_cast<std::size_t>(c.rows * c.out) * 2),
                                      run_time_output.buffer.bytes().read().first(
                                          static_cast<std::size_t>(c.rows * c.out) * 2)),
                   std::string(c.name) +
                       ": the widths compiled in give the bits of the widths read at run time");

    std::vector<double> exact(static_cast<std::size_t>(c.rows * c.out));
    std::vector<double> magnitude(exact.size());
    const auto gates = gate.bytes().values<float>();
    for (std::int64_t u = 0; u < c.rows; ++u) {
        for (std::int64_t n = 0; n < c.out; ++n) {
            double sum = 0.0, terms = 0.0;
            for (std::int64_t k = 0; k < c.in; ++k) {
                const double term = input.values[static_cast<std::size_t>(u * c.in + k)] *
                                    weight.read[static_cast<std::size_t>(n * c.in + k)];
                sum += term;
                terms += std::fabs(term);
            }
            double value = sum + (c.bias ? bias.read[static_cast<std::size_t>(n)] : 0.0);
            double error = terms;
            if (c.gelu) {
                error = 1.2 * terms + 0.5e-5 * std::fabs(value) / kSumTolerance;
                value = gelu_tanh(value);
            }
            if (c.silu) {
                // SiLU's slope is at most 1.1; the precise exponential adds a unit of rounding.
                error = 1.1 * terms + 1.2e-7 * std::fabs(value) / kSumTolerance;
                value = silu_exact(value);
            }
            if (c.gate != 0) {
                const double factor = static_cast<double>(gates[(c.gate == 2 ? u * c.out : 0) + n]);
                value *= factor;
                error *= std::fabs(factor);
            }
            const auto index = static_cast<std::size_t>(u * c.out + n);
            if (c.residual) {
                value += residual[index];
            }
            exact[index] = value;
            magnitude[index] = error;
        }
    }
    expect_close(c.name, output.signal, output.buffer, exact, magnitude);
}

// A Linear storing F32 weights: a BF16 weight about 2^20 times a checkpoint's, beyond what FP16
// storage holds, in the kn and nk layouts, from F16 and F32 inputs into F32 against CPU loops in
// double; an F16 output from such a layer is refused.
void check_f32_weights(runtime::Gpu& gpu, const ProductKernels& kernels) {
    using L = layers::Linear::Layout;
    constexpr std::int64_t rows = 70, in = 72, out = 100;
    const Weight weight =
        make_weight(gpu, static_cast<std::size_t>(out * in),
                    1048576.0f / std::sqrt(static_cast<float>(in)), DType::f32, 41);
    const Weight bias = make_weight(gpu, static_cast<std::size_t>(out), 0.3f, DType::f32, 42);
    const TensorView weight_view = runtime::view(weight.buffer, DType::bf16, {out, in});
    const TensorView bias_view = runtime::view(bias.buffer, DType::bf16, {out});
    KINOMTL_EXPECT(
        std::ranges::any_of(weight.read, [](double w) { return std::fabs(w) > 65504.0; }),
        "the weight holds values past FP16's largest");
    for (const L layout : {L::kn, L::nk}) {
        layers::Linear::Options options{layout, 1};
        options.weights = DType::f32;
        const layers::Linear linear(gpu, kernels, weight_view, &bias_view, options, "F32 weights");
        for (const DType type : {DType::f16, DType::f32}) {
            const HostSignal input = make_signal(gpu, type, rows, in, 0, 1.0f, 43);
            const HostSignal output = make_signal(gpu, DType::f32, rows, out, 0, 1.0f, 0, true);
            runtime::CommandBuffer commands = gpu.begin("linear, F32 weights");
            linear.prepare(commands);
            linear.encode(kernels, commands, input.signal, output.signal);
            gpu.wait(gpu.commit(commands));
            std::vector<double> exact(static_cast<std::size_t>(rows * out));
            std::vector<double> magnitude(exact.size());
            for (std::int64_t u = 0; u < rows; ++u) {
                for (std::int64_t n = 0; n < out; ++n) {
                    double sum = bias.read[static_cast<std::size_t>(n)];
                    double terms = std::fabs(sum);
                    for (std::int64_t k = 0; k < in; ++k) {
                        const double term = input.values[static_cast<std::size_t>(u * in + k)] *
                                            weight.read[static_cast<std::size_t>(n * in + k)];
                        sum += term;
                        terms += std::fabs(term);
                    }
                    exact[static_cast<std::size_t>(u * out + n)] = sum;
                    magnitude[static_cast<std::size_t>(u * out + n)] = terms;
                }
            }
            expect_close(std::string("Linear ") + (layout == L::kn ? "kn" : "nk") +
                             ", F32 weights, " + runtime::dtype_name(type) + " input",
                         output.signal, output.buffer, exact, magnitude);
        }
        const HostSignal input = make_signal(gpu, DType::f16, rows, in, 0, 1.0f, 43);
        const HostSignal half = make_signal(gpu, DType::f16, rows, out, 0, 1.0f, 0, true);
        runtime::CommandBuffer commands = gpu.begin("linear, F32 weights, F16 output");
        const std::string refused =
            thrown([&] { linear.encode(kernels, commands, input.signal, half.signal); });
        gpu.wait(gpu.commit(commands));
        KINOMTL_EXPECT(refused.contains("the output must be F32"),
                       "an F16 output from F32 weights is refused: " + refused);
    }
}

// A Linear refuses blocks that do not divide its input, and blocks outside nk_blocked.
void check_linear_refusals(runtime::Gpu& gpu, const ProductKernels& kernels) {
    const Weight weight = make_weight(gpu, 40 * 100, 0.1f, DType::f16, 31);
    const TensorView view = runtime::view(weight.buffer, DType::bf16, {40, 100});
    using L = layers::Linear::Layout;
    for (const auto& [layout, blocks, what] :
         {std::tuple{L::nk_blocked, 3, "three blocks of 100 inputs"},
          std::tuple{L::kn, 2, "blocks in the kn layout"}}) {
        bool refused = false;
        try {
            const layers::Linear linear(gpu, kernels, view, nullptr, {layout, blocks}, "refused");
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, std::string("a Linear accepted ") + what);
    }
}

// A Linear rebound to another weight and bias of its shape, in each layout, gives the bits of one
// made from them, under their label. A weight of another shape, no bias for a layer with one and a
// bias for one without are refused, and the layer keeps the weights it had.
void check_linear_rebind(runtime::Gpu& gpu, const ProductKernels& kernels) {
    using L = layers::Linear::Layout;
    constexpr std::int64_t kRows = 9, kIn = 64, kOut = 48;
    const HostSignal input = make_signal(gpu, DType::f16, kRows, kIn, 0, 1.0f, 41);
    const Weight first = make_weight(gpu, kOut * kIn, 0.125f, DType::f16, 42);
    const Weight second = make_weight(gpu, kOut * kIn, 0.125f, DType::f16, 43);
    const Weight wide = make_weight(gpu, kOut * (kIn + 8), 0.125f, DType::f16, 44);
    const Weight first_bias = make_weight(gpu, kOut, 0.3f, DType::f32, 45);
    const Weight second_bias = make_weight(gpu, kOut, 0.3f, DType::f32, 46);
    const auto matrix = [](const Weight& weight, std::int64_t in) {
        return runtime::view(weight.buffer, DType::bf16, {kOut, in});
    };
    const TensorView first_bias_view = runtime::view(first_bias.buffer, DType::bf16, {kOut});
    const TensorView second_bias_view = runtime::view(second_bias.buffer, DType::bf16, {kOut});
    const auto output_bytes = [&](const HostSignal& host) {
        const auto bytes =
            host.buffer.bytes().read().first(static_cast<std::size_t>(kRows * kOut) * 2);
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    };
    for (const auto& [layout, blocks, name] :
         {std::tuple{L::kn, 1, "kn"}, std::tuple{L::nk, 1, "nk"},
          std::tuple{L::nk_blocked, 2, "nk_blocked"}}) {
        layers::Linear rebound(gpu, kernels, matrix(first, kIn), &first_bias_view, {layout, blocks},
                               "first");
        const layers::Linear made(gpu, kernels, matrix(second, kIn), &second_bias_view,
                                  {layout, blocks}, "second");
        HostSignal before = make_signal(gpu, DType::f16, kRows, kOut, 0, 1.0f, 0, true);
        {
            runtime::CommandBuffer commands = gpu.begin("linear before its rebind");
            rebound.prepare(commands);
            rebound.encode(kernels, commands, input.signal, before.signal);
            gpu.wait(gpu.commit(commands));
        }
        rebound.rebind(matrix(second, kIn), &second_bias_view, "second");
        HostSignal output = make_signal(gpu, DType::f16, kRows, kOut, 0, 1.0f, 0, true);
        HostSignal expected = make_signal(gpu, DType::f16, kRows, kOut, 0, 1.0f, 0, true);
        const auto run = [&](HostSignal& into) {
            runtime::CommandBuffer commands = gpu.begin("linear rebound");
            rebound.prepare(commands);
            made.prepare(commands);
            rebound.encode(kernels, commands, input.signal, into.signal);
            made.encode(kernels, commands, input.signal, expected.signal);
            gpu.wait(gpu.commit(commands));
        };
        run(output);
        KINOMTL_EXPECT(output_bytes(output) == output_bytes(expected) &&
                           output_bytes(before) != output_bytes(expected) &&
                           rebound.label() == "second",
                       std::string(name) +
                           ": a rebound Linear gives the bits of one made from its new weight, "
                           "under its label");

        const std::string misshapen =
            thrown([&] { rebound.rebind(matrix(wide, kIn + 8), &second_bias_view, "wide"); });
        const std::string no_bias =
            thrown([&] { rebound.rebind(matrix(first, kIn), nullptr, "no bias"); });
        layers::Linear unbiased(gpu, kernels, matrix(first, kIn), nullptr, {layout, blocks},
                                "unbiased");
        const std::string extra_bias =
            thrown([&] { unbiased.rebind(matrix(second, kIn), &second_bias_view, "extra"); });
        KINOMTL_EXPECT(
            misshapen.contains("wide: the layer's weight is [48, 64], not") &&
                no_bias.contains("no bias: the weights have a bias, and none was given") &&
                extra_bias.contains("extra: the weights have no bias, and one was given"),
            std::string(name) + ": rebinds that do not fit are refused: " + misshapen + "; " +
                no_bias + "; " + extra_bias);
        HostSignal after = make_signal(gpu, DType::f16, kRows, kOut, 0, 1.0f, 0, true);
        run(after);
        KINOMTL_EXPECT(output_bytes(after) == output_bytes(expected) && rebound.label() == "second",
                       std::string(name) + ": a refused rebind leaves the layer as it was");
    }
}

// A layer's outputs placed by its product's store, on a grid whose rows cross 32-row tiles: a
// (2, 2, 2) depth-to-space of 32 channels a position, its first frame dropped, which stores whole
// tiles of one position, and an unpatchify of 3 channels, which places each column; each the bits
// of the same layer's rows rearranged on the CPU, and nothing written where no output lands.
void check_placed(runtime::Gpu& gpu, const ProductKernels& kernels) {
    using kernels::ChannelPlacement;
    const struct {
        const char* name;
        ChannelPlacement placement;
        std::int64_t channels;
    } cases[] = {{"depth-to-space (2, 2, 2) dropping the first frame",
                  ChannelPlacement::depth_to_space(2, 2, 2), 32},
                 {"unpatchify by 4", ChannelPlacement::unpatchify(4), 3}};
    const std::int64_t frames = 3, height = 5, width = 7, in = 64;
    const std::int64_t rows = frames * height * width;
    std::uint64_t seed = 31;
    for (const auto& c : cases) {
        const ChannelPlacement& pl = c.placement;
        const std::int64_t out = c.channels * pl.factor();
        const HostSignal input = make_signal(gpu, DType::f16, rows, in, 0, 1.0f, seed++);
        const Weight weight =
            make_weight(gpu, static_cast<std::size_t>(out * in), 0.125f, DType::f16, seed++);
        const Weight bias =
            make_weight(gpu, static_cast<std::size_t>(out), 0.3f, DType::f32, seed++);
        const TensorView bias_view = runtime::view(bias.buffer, DType::bf16, {out});
        const layers::Linear linear(gpu, kernels,
                                    runtime::view(weight.buffer, DType::bf16, {out, in}),
                                    &bias_view, {}, c.name);
        const kernels::product::Placement placement =
            pl.product_placement({frames, height, width, in}, static_cast<int>(out));
        const kernels::VolumeShape placed = pl.output_shape({frames, height, width, out});
        HostSignal plain = make_signal(gpu, DType::f16, rows, out, 0, 1.0f, 0, true);
        HostSignal stored =
            make_signal(gpu, DType::f16, placed.pixels(), c.channels, 0, 1.0f, 0, true);
        runtime::CommandBuffer commands = gpu.begin("placed linear");
        linear.prepare(commands);
        linear.encode(kernels, commands, input.signal, plain.signal);
        linear.encode(kernels, commands, input.signal, stored.signal, {.placement = &placement});
        gpu.wait(gpu.commit(commands));
        // Column k = sub * channels + c of token (f, y, x) lands where the placement puts it.
        std::vector<std::uint16_t> expected(static_cast<std::size_t>(placed.elements()), kHalfNan);
        for (std::int64_t u = 0; u < rows; ++u) {
            const std::int64_t f = u / (height * width), y = u / width % height, x = u % width;
            for (std::int64_t k = 0; k < out; ++k) {
                const std::int64_t sub = k / c.channels, ch = k % c.channels;
                const std::int64_t dw = sub % pl.stride_w, dh = sub / pl.stride_w % pl.stride_h,
                                   dt = sub / (pl.stride_w * pl.stride_h);
                const std::int64_t of = f * pl.stride_t + dt - (pl.drops_first_frame() ? 1 : 0);
                if (of < 0) {
                    continue;
                }
                const std::int64_t at =
                    ((of * placed.height + y * pl.stride_h + dh) * placed.width + x * pl.stride_w +
                     dw) *
                        c.channels +
                    ch;
                expected[static_cast<std::size_t>(at)] =
                    plain.buffer.bytes().load<std::uint16_t>(static_cast<std::size_t>(u * out + k));
            }
        }
        bool same = true;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            same = same && stored.buffer.bytes().load<std::uint16_t>(i) == expected[i];
        }
        KINOMTL_EXPECT(same,
                       std::string(c.name) + ": the placed outputs are not the rows rearranged");
    }
}

}  // namespace

namespace {

void check_build_for(runtime::Gpu& gpu, const ProductKernels& kernels) {
    const Weight weight = make_weight(gpu, 96 * 64, 0.1f, DType::f16, 31);
    const Weight bias = make_weight(gpu, 96, 0.1f, DType::f32, 32);
    const TensorView bias_view = runtime::view(bias.buffer, DType::bf16, {96});
    const layers::Linear linear(gpu, kernels, runtime::view(weight.buffer, DType::bf16, {96, 64}),
                                &bias_view, {.layout = layers::Linear::Layout::nk}, "build_for");
    const Signal one, another;
    // Eight threads at once, half naming one residual and half another, then rows alone.
    std::vector<const runtime::Pipeline*> residual(8, nullptr);
    std::vector<std::function<void()>> jobs;
    for (std::size_t index = 0; index < residual.size(); ++index) {
        jobs.emplace_back([&, index] {
            residual[index] = &linear.build_for(kernels, DType::f16, DType::f16,
                                                {.residual = index % 2 == 0 ? &one : &another});
        });
    }
    runtime::run_concurrently(jobs);
    KINOMTL_EXPECT(std::ranges::all_of(residual, [&](const auto* p) { return p == residual[0]; }) &&
                       residual[0]->valid(),
                   "a kind of call has one pipeline, whichever thread builds it and whatever "
                   "residual it names");
    const runtime::Pipeline& rows = linear.build_for(kernels, DType::f16, DType::f16);
    const runtime::Pipeline& gated =
        linear.build_for(kernels, DType::f16, DType::f16, {.gate = 16, .residual = &one});
    KINOMTL_EXPECT(&rows != residual[0] && &gated != residual[0] && &gated != &rows,
                   "and other kinds have their own");
    KINOMTL_EXPECT(&layers::Linear::build_for(kernels, 64, 96, true, linear.options(), DType::f16,
                                              DType::f16, {.residual = &another}) == residual[0],
                   "an unbound layer's widths and options give the bound layer's pipeline");
}

}  // namespace

int main() {
    return kinomtl::test::run("linear", [] {
        runtime::Gpu gpu;
        const ProductKernels kernels(gpu);
        using L = layers::Linear::Layout;
        check_linear_layer(gpu, kernels,
                           {"Linear kn, bias", 70, 72, 100, L::kn, 1, true, false, 0, false, 21});
        check_linear_layer(
            gpu, kernels,
            {"Linear nk, bias, GELU", 300, 72, 100, L::nk, 1, true, true, 0, false, 22});
        check_linear_layer(gpu, kernels,
                           {"Linear nk_blocked, three blocks, no bias, one gate row, residual in "
                            "place",
                            300, 96, 100, L::nk_blocked, 3, false, false, 1, true, 23});
        check_linear_layer(gpu, kernels,
                           {"Linear nk_blocked, four blocks, bias, a gate row per output row, "
                            "residual in place",
                            70, 128, 40, L::nk_blocked, 4, true, false, 2, true, 24});
        // The timestep MLP's first layer: one row, SiLU after the bias.
        check_linear_layer(gpu, kernels,
                           {"Linear kn, one row, bias, SiLU", 1, 72, 100, L::kn, 1, true, false, 0,
                            false, 25, true});
        check_f32_weights(gpu, kernels);
        check_placed(gpu, kernels);
        check_linear_refusals(gpu, kernels);
        check_linear_rebind(gpu, kernels);
        check_build_for(gpu, kernels);
    });
}
