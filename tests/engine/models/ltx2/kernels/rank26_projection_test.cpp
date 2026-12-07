// The rank-26 attention projections (kernels/rank26_projection.hpp) against Linear's dense
// products. On integer operands in [-2, 2], for which every form, product and sum is exact, each
// layout gives the dense product's bits: three shapes, F16 rows with and without a bias, F32 and
// F16 rows with a gate and a residual, chunks of 30 rows (partial blocks in every layout of four
// block rows), row counts that end in a partial chunk, and a canary row after the output that
// neither writes. The layout rule takes each projection's measured layouts from their floors, the
// dense product below them, and a call through it gives that layout's bits. The scratch holds the
// weight forms of the largest call's layers and two chunks' left forms and products. On smooth
// operands a chunk's rows give the bits they give alone, whatever rows follow them, and layers of
// one input in one call give each layer's bits from a call of its own, with and without a gate and
// a residual. A call it was not built for, a gate without a residual, a layer not in the kn layout,
// a layout that takes none of its calls, more layers than a use's and layers of other widths are
// refused.
#include "engine/models/ltx2/kernels/rank26_projection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/layers/linear.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using layers::Linear;
using ltx2::Rank26Projections;
using runtime::Buffer;
using runtime::DType;
using runtime::Signal;

constexpr std::string_view kLayouts[] = {"012", "102", "120"};

using test::shared;

// Integers in [-2, 2].
float integer_value(std::size_t i, double phase) {
    return static_cast<float>(
        std::round(std::sin(static_cast<double>(i) * 0.7310585 + phase) * 2.0));
}

void fill(Buffer& buffer, DType dtype, std::int64_t count, double phase, bool integers) {
    for (std::int64_t i = 0; i < count; ++i) {
        const float value =
            integers ? integer_value(static_cast<std::size_t>(i), phase)
                     : static_cast<float>(std::sin(static_cast<double>(i) * 0.37 + phase));
        if (dtype == DType::f32) {
            buffer.bytes().store<float>(i, value);
        } else {
            buffer.bytes().store<_Float16>(i, static_cast<_Float16>(value));
        }
    }
}

// A layer of `in` to `out` features with integer or smooth weights and bias, prepared.
struct Layer {
    Buffer weight;
    Buffer bias;
    Linear linear;
};

Layer make_layer(runtime::Gpu& gpu, const kernels::ProductKernels& kernels, std::int64_t in,
                 std::int64_t out, bool with_bias, bool integers, double phase = 1.0) {
    Buffer weight = shared(gpu, static_cast<std::size_t>(in * out) * 2, "weight");
    Buffer bias = shared(gpu, static_cast<std::size_t>(out) * 4, "bias");
    fill(weight, DType::f16, in * out, phase, integers);
    fill(bias, DType::f32, out, phase + 1.0, integers);
    const runtime::TensorView weight_view = runtime::view(weight, DType::f16, {out, in});
    const runtime::TensorView bias_view = runtime::view(bias, DType::f32, {out});
    Linear linear(gpu, kernels, weight_view, with_bias ? &bias_view : nullptr,
                  {Linear::Layout::kn, 1}, "projection");
    runtime::CommandBuffer commands = gpu.begin("prepare");
    linear.prepare(commands);
    gpu.wait(gpu.commit(commands));
    return {std::move(weight), std::move(bias), std::move(linear)};
}

void check_exact(runtime::Gpu& gpu, const kernels::ProductKernels& kernels) {
    struct Shape {
        std::int64_t in, out;
    };
    struct Combo {
        DType output;
        bool bias, accumulate;
    };
    const Shape shapes[] = {{128, 256}, {256, 128}, {256, 256}};
    const Combo combos[] = {{DType::f16, true, false},
                            {DType::f16, false, false},
                            {DType::f32, true, true},
                            {DType::f16, true, true}};
    constexpr std::int64_t kMost = 69, kChunk = 30;
    const std::int64_t row_counts[] = {69, 64, 3};
    int exact = 0, cases = 0;
    std::string first_failure;
    for (const Shape& shape : shapes) {
        const std::int64_t in = shape.in, out = shape.out;
        Buffer input = shared(gpu, static_cast<std::size_t>(kMost * in) * 2, "input");
        Buffer gate = shared(gpu, static_cast<std::size_t>(out) * 4, "gate");
        fill(input, DType::f16, kMost * in, 0.0, true);
        for (std::int64_t i = 0; i < out; ++i) {
            gate.bytes().store<float>(i, 0.5f);
        }
        for (const Combo& combo : combos) {
            const Layer layer = make_layer(gpu, kernels, in, out, combo.bias, true);
            const Rank26Projections::Use use{in, out, combo.output};
            const Rank26Projections projections(gpu, kernels, {&use, 1}, kMost, kChunk, kLayouts);
            const std::size_t element = runtime::dtype_size(combo.output);
            // One row more than the output: a canary neither product may write.
            const std::size_t bytes = static_cast<std::size_t>((kMost + 1) * out) * element;
            Buffer residual = shared(gpu, bytes, "residual");
            fill(residual, combo.output, kMost * out, 3.0, true);
            Buffer outputs[2] = {shared(gpu, bytes, "dense"), shared(gpu, bytes, "rank-26")};
            for (const std::string_view axes : kLayouts) {
                for (const std::int64_t rows : row_counts) {
                    for (Buffer& buffer : outputs) {
                        std::ranges::fill(buffer.bytes().write().first(bytes), std::byte{0x7B});
                    }
                    const Signal x = Signal::in(input, DType::f16, rows, in, 0);
                    const Signal r = Signal::in(residual, combo.output, rows, out, 0);
                    const Signal dense_out = Signal::in(outputs[0], combo.output, rows, out, 0);
                    const Signal fast_out = Signal::in(outputs[1], combo.output, rows, out, 0);
                    const std::uint64_t g = combo.accumulate ? gate.gpu_address() : 0;
                    const Signal* rp = combo.accumulate ? &r : nullptr;
                    runtime::CommandBuffer commands = gpu.begin("rank-26 projection test");
                    layer.linear.encode(kernels, commands, x, dense_out,
                                        {.gate = g, .residual = rp});
                    projections.encode(commands, axes, layer.linear.weights(), x, fast_out, g, rp);
                    gpu.wait(gpu.commit(commands));
                    const std::size_t written = static_cast<std::size_t>(rows * out) * element;
                    const auto a = outputs[0].bytes().read();
                    const auto b = outputs[1].bytes().read();
                    bool same = std::ranges::equal(a.first(written), b.first(written));
                    for (std::size_t i = written; i < bytes; ++i) {
                        same = same && a[i] == std::byte{0x7B} && b[i] == std::byte{0x7B};
                    }
                    ++cases;
                    exact += same ? 1 : 0;
                    if (!same && first_failure.empty()) {
                        first_failure = std::to_string(in) + " to " + std::to_string(out) + ", " +
                                        std::string(runtime::dtype_name(combo.output)) +
                                        (combo.bias ? " with" : " without") + " a bias" +
                                        (combo.accumulate ? ", gate and residual" : "") +
                                        ", layout " + std::string(axes) + ", " +
                                        std::to_string(rows) + " rows";
                    }
                }
            }
        }
    }
    KINOMTL_EXPECT(exact == cases,
                   "every layout gives the dense product's bits on exact operands, its rows and "
                   "none past them (" +
                       std::to_string(exact) + " of " + std::to_string(cases) +
                       "; first: " + first_failure + ")");
}

void check_rule() {
    struct Case {
        std::int64_t in, out, rows;
        std::string_view axes;
    };
    const Case cases[] = {
        {4096, 4096, 511, ""},     {4096, 4096, 512, "012"},   {4096, 4096, 3071, "012"},
        {4096, 4096, 3072, "102"}, {4096, 4096, 52416, "102"}, {4096, 2048, 511, ""},
        {4096, 2048, 512, "012"},  {4096, 2048, 4095, "012"},  {4096, 2048, 4096, "120"},
        {2048, 4096, 4095, ""},    {2048, 4096, 4096, "102"},  {4096, 96, 8192, ""},
        {96, 96, 8192, ""}};
    std::string wrong;
    for (const Case& c : cases) {
        const std::string_view got = Rank26Projections::layout(c.in, c.out, c.rows);
        if (got != c.axes && wrong.empty()) {
            wrong = std::to_string(c.in) + " to " + std::to_string(c.out) + " at " +
                    std::to_string(c.rows) + " rows: '" + std::string(got) + "'";
        }
    }
    KINOMTL_EXPECT(wrong.empty(),
                   "each projection's layout from its measured floor, dense below it and at "
                   "widths no layout takes (" +
                       wrong + ")");
}

void check_rule_encode(runtime::Gpu& gpu, const kernels::ProductKernels& kernels) {
    constexpr std::int64_t kIn = 128, kOut = 128, kMost = 3072;
    const Layer layer = make_layer(gpu, kernels, kIn, kOut, true, false);
    const Rank26Projections::Use use{kIn, kOut, DType::f16};
    const Rank26Projections projections(gpu, kernels, {&use, 1}, kMost);
    const Rank26Projections explicit_layouts(gpu, kernels, {&use, 1}, kMost,
                                             Rank26Projections::kChunkRows, kLayouts);
    const Rank26Projections below(gpu, kernels, {&use, 1}, 511);
    KINOMTL_EXPECT(below.empty() && !projections.empty(),
                   "a set whose calls never reach a floor takes none");
    // Two uses through 012 and 102 in chunks of 30 rows, the first of two layers and the larger:
    // the largest weight forms are 102's of the 256 to 256 use, for each of its layers, and so are
    // the largest left forms, its chunk 8 block rows (30 / 4, rounded up); the largest products
    // are 012's, its chunk 15 block rows. Left forms and products take two chunks each.
    const Rank26Projections::Use two[] = {{256, 256, DType::f16, 2}, {128, 256, DType::f32}};
    const std::string_view both[] = {"012", "102"};
    const Rank26Projections sized(gpu, kernels, two, 100, 30, both);
    const std::size_t weight = 2 * 26 * (256 / 2) * (256 / 4) * 2;  // 102: K / 2 by N / 4
    const std::size_t left = 2 * 26 * 8 * (256 / 2) * 2;            // 102: 8 by K / 2
    const std::size_t products = 2 * 26 * 15 * (256 / 4) * 4;       // 012: 15 by N / 4, F32
    KINOMTL_EXPECT(sized.scratch_bytes() == weight + left + products,
                   "the scratch holds the weight forms of the largest call's layers and two "
                   "chunks' left forms and products (" +
                       std::to_string(sized.scratch_bytes()) + " bytes)");
    Buffer input = shared(gpu, static_cast<std::size_t>(kMost * kIn) * 2, "input");
    fill(input, DType::f16, kMost * kIn, 0.0, false);
    const std::size_t bytes = static_cast<std::size_t>(kMost * kOut) * 2;
    Buffer ruled = shared(gpu, bytes, "ruled");
    Buffer named = shared(gpu, bytes, "named");
    bool all_same = true;
    bool dense_untouched = true;
    for (const std::int64_t rows : {511, 512, 3072}) {
        std::ranges::fill(ruled.bytes().write().first(bytes), std::byte{0x7B});
        std::ranges::fill(named.bytes().write().first(bytes), std::byte{0x5C});
        const Signal x = Signal::in(input, DType::f16, rows, kIn, 0);
        const Signal y = Signal::in(ruled, DType::f16, rows, kOut, 0);
        const Signal z = Signal::in(named, DType::f16, rows, kOut, 0);
        runtime::CommandBuffer commands = gpu.begin("rank-26 projection rule test");
        const bool taken = projections.encode(commands, layer.linear.weights(), x, y);
        const std::string_view axes = rows < 3072 ? "012" : "102";
        if (taken) {
            explicit_layouts.encode(commands, axes, layer.linear.weights(), x, z);
        }
        gpu.wait(gpu.commit(commands));
        if (rows < 512) {
            const auto p = ruled.bytes().values<unsigned char>();
            for (std::size_t i = 0; i < bytes; ++i) {
                dense_untouched = dense_untouched && p[i] == 0x7B;
            }
            dense_untouched = dense_untouched && !taken;
        } else {
            all_same = all_same && taken &&
                       std::ranges::equal(
                           ruled.bytes().read().first(static_cast<std::size_t>(rows * kOut) * 2),
                           named.bytes().read().first(static_cast<std::size_t>(rows * kOut) * 2));
        }
    }
    KINOMTL_EXPECT(dense_untouched, "below the floor a call is not taken and writes nothing");
    KINOMTL_EXPECT(all_same,
                   "from the floor a call takes the rule's layout, 012 at 512 rows and 102 at "
                   "3,072, its bits");
}

// On smooth operands, where rounding would carry a stray row's value into its neighbors' outputs:
// a call's first chunk of 30 rows gives the bits a call of those 30 rows alone gives, whatever rows
// follow them in the input. Its last block rows past the chunk read zero.
void check_own_rows(runtime::Gpu& gpu, const kernels::ProductKernels& kernels) {
    constexpr std::int64_t kIn = 256, kOut = 256, kRows = 69, kChunk = 30;
    const Layer layer = make_layer(gpu, kernels, kIn, kOut, true, false);
    const Rank26Projections::Use use{kIn, kOut, DType::f16};
    const Rank26Projections projections(gpu, kernels, {&use, 1}, kRows, kChunk, kLayouts);
    Buffer whole = shared(gpu, static_cast<std::size_t>(kRows * kIn) * 2, "whole");
    Buffer alone = shared(gpu, static_cast<std::size_t>(kRows * kIn) * 2, "alone");
    fill(whole, DType::f16, kRows * kIn, 0.0, false);
    fill(alone, DType::f16, kRows * kIn, 4.0, false);
    alone.bytes().copy_from(whole.bytes().read().first(static_cast<std::size_t>(kChunk * kIn) * 2));
    const std::size_t bytes = static_cast<std::size_t>(kRows * kOut) * 2;
    Buffer whole_out = shared(gpu, bytes, "whole output");
    Buffer alone_out = shared(gpu, bytes, "alone output");
    std::string differing;
    for (const std::string_view axes : kLayouts) {
        runtime::CommandBuffer commands = gpu.begin("rank-26 projection own rows test");
        projections.encode(commands, axes, layer.linear.weights(),
                           Signal::in(whole, DType::f16, kRows, kIn, 0),
                           Signal::in(whole_out, DType::f16, kRows, kOut, 0));
        projections.encode(commands, axes, layer.linear.weights(),
                           Signal::in(alone, DType::f16, kChunk, kIn, 0),
                           Signal::in(alone_out, DType::f16, kChunk, kOut, 0));
        gpu.wait(gpu.commit(commands));
        if (!std::ranges::equal(
                whole_out.bytes().read().first(static_cast<std::size_t>(kChunk * kOut) * 2),
                alone_out.bytes().read().first(static_cast<std::size_t>(kChunk * kOut) * 2))) {
            differing += " " + std::string(axes);
        }
    }
    KINOMTL_EXPECT(differing.empty(),
                   "a chunk's rows give the bits they give alone, whatever rows follow them "
                   "(differing in layouts" +
                       differing + ")");
}

// On smooth operands, in chunks of 30 rows over 69: three layers of one input in one call give
// each layer's bits from a call of its own, F16 with a bias; so do two with a gate and an F32
// residual. In every layout.
void check_layers(runtime::Gpu& gpu, const kernels::ProductKernels& kernels) {
    constexpr std::int64_t kIn = 256, kOut = 256, kRows = 69, kChunk = 30;
    const Rank26Projections::Use uses[] = {{kIn, kOut, DType::f16, 3}, {kIn, kOut, DType::f32, 2}};
    const Rank26Projections projections(gpu, kernels, uses, kRows, kChunk, kLayouts);
    const std::array<Layer, 3> layers = {make_layer(gpu, kernels, kIn, kOut, true, false, 1.0),
                                         make_layer(gpu, kernels, kIn, kOut, true, false, 5.0),
                                         make_layer(gpu, kernels, kIn, kOut, true, false, 9.0)};
    Buffer input = shared(gpu, static_cast<std::size_t>(kRows * kIn) * 2, "input");
    fill(input, DType::f16, kRows * kIn, 0.0, false);
    Buffer gate = shared(gpu, static_cast<std::size_t>(kOut) * 4, "gate");
    fill(gate, DType::f32, kOut, 7.0, false);
    Buffer residual = shared(gpu, static_cast<std::size_t>(kRows * kOut) * 4, "residual");
    fill(residual, DType::f32, kRows * kOut, 3.0, false);
    const Signal x = Signal::in(input, DType::f16, kRows, kIn, 0);
    const Signal r = Signal::in(residual, DType::f32, kRows, kOut, 0);
    const std::size_t half_bytes = static_cast<std::size_t>(kRows * kOut) * 2;
    const std::size_t float_bytes = static_cast<std::size_t>(kRows * kOut) * 4;
    std::vector<Buffer> together, alone;
    for (int i = 0; i < 3; ++i) {
        together.push_back(shared(gpu, half_bytes, "together"));
        alone.push_back(shared(gpu, half_bytes, "alone"));
    }
    for (int i = 0; i < 2; ++i) {
        together.push_back(shared(gpu, float_bytes, "together, gated"));
        alone.push_back(shared(gpu, float_bytes, "alone, gated"));
    }
    std::string differing;
    for (const std::string_view axes : kLayouts) {
        for (std::size_t i = 0; i < together.size(); ++i) {
            std::ranges::fill(together[i].bytes().write(), std::byte{0x7B});
            std::ranges::fill(alone[i].bytes().write(), std::byte{0x5C});
        }
        const auto out = [&](std::vector<Buffer>& buffers, int i) {
            return Signal::in(buffers[static_cast<std::size_t>(i)], i < 3 ? DType::f16 : DType::f32,
                              kRows, kOut, 0);
        };
        const std::uint64_t g = gate.gpu_address();
        const Rank26Projections::Layer three[] = {{layers[0].linear.weights(), out(together, 0)},
                                                  {layers[1].linear.weights(), out(together, 1)},
                                                  {layers[2].linear.weights(), out(together, 2)}};
        const Rank26Projections::Layer two_gated[] = {
            {layers[0].linear.weights(), out(together, 3), g, &r},
            {layers[2].linear.weights(), out(together, 4), g, &r}};
        runtime::CommandBuffer commands = gpu.begin("rank-26 projection layers test");
        projections.encode(commands, axes, three, x);
        projections.encode(commands, axes, two_gated, x);
        for (int i = 0; i < 3; ++i) {
            projections.encode(commands, axes, layers[i].linear.weights(), x, out(alone, i));
        }
        projections.encode(commands, axes, layers[0].linear.weights(), x, out(alone, 3), g, &r);
        projections.encode(commands, axes, layers[2].linear.weights(), x, out(alone, 4), g, &r);
        gpu.wait(gpu.commit(commands));
        for (std::size_t i = 0; i < together.size(); ++i) {
            if (!std::ranges::equal(together[i].bytes().read().first(together[i].size()),
                                    alone[i].bytes().read().first(together[i].size()))) {
                differing += " " + std::string(axes) + "/" + std::to_string(i);
            }
        }
    }
    KINOMTL_EXPECT(differing.empty(),
                   "layers of one input in one call give each layer's bits from a call of its own "
                   "(differing, layout/output:" +
                       differing + ")");
}

void check_refusals(runtime::Gpu& gpu, const kernels::ProductKernels& kernels) {
    constexpr std::int64_t kIn = 128, kOut = 256, kRows = 8;
    const Layer layer = make_layer(gpu, kernels, kIn, kOut, true, true);
    const Rank26Projections::Use use{kIn, kOut, DType::f16};
    const Rank26Projections projections(gpu, kernels, {&use, 1}, kRows, 32, kLayouts);
    Buffer input = shared(gpu, static_cast<std::size_t>(kRows * kIn) * 2, "input");
    Buffer output = shared(gpu, static_cast<std::size_t>(kRows * kOut) * 4, "output");
    Buffer gate = shared(gpu, static_cast<std::size_t>(kOut) * 4, "gate");
    const Signal x = Signal::in(input, DType::f16, kRows, kIn, 0);
    const auto refusal = [&](const auto& call) {
        try {
            call();
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string("(none)");
    };
    const auto says = [](const std::string& message, const char* part) {
        return message.find(part) != std::string::npos;
    };
    const std::string wrong_output = refusal([&] {
        runtime::CommandBuffer commands = gpu.begin("refused");
        projections.encode(commands, "012", layer.linear.weights(), x,
                           Signal::in(output, DType::f32, kRows, kOut, 0));
    });
    const std::string wider = refusal([&] {
        const Layer square = make_layer(gpu, kernels, kOut, kOut, true, true);
        Buffer rows = shared(gpu, static_cast<std::size_t>(kRows * kOut) * 2, "wide input");
        runtime::CommandBuffer commands = gpu.begin("refused");
        projections.encode(commands, "012", square.linear.weights(),
                           Signal::in(rows, DType::f16, kRows, kOut, 0),
                           Signal::in(output, DType::f16, kRows, kOut, 0));
    });
    const std::string lone_gate = refusal([&] {
        runtime::CommandBuffer commands = gpu.begin("refused");
        projections.encode(commands, "012", layer.linear.weights(), x,
                           Signal::in(output, DType::f16, kRows, kOut, 0), gate.gpu_address());
    });
    const std::string not_kn = refusal([&] {
        Buffer weight = shared(gpu, static_cast<std::size_t>(kIn * kOut) * 2, "nk weight");
        const Linear nk(gpu, kernels, runtime::view(weight, DType::f16, {kOut, kIn}), nullptr,
                        {Linear::Layout::nk, 1}, "nk projection");
        runtime::CommandBuffer commands = gpu.begin("refused");
        projections.encode(commands, "012", nk.weights(), x,
                           Signal::in(output, DType::f16, kRows, kOut, 0));
    });
    const Rank26Projections::Use narrow{96, 96, DType::f16};
    const std::string_view named[] = {"102"};
    const std::string no_use = refusal(
        [&] { const Rank26Projections unused(gpu, kernels, {&narrow, 1}, kRows, 32, named); });
    Buffer second = shared(gpu, static_cast<std::size_t>(kRows * kOut) * 2, "second output");
    const std::string too_many = refusal([&] {
        const Rank26Projections::Layer pair[] = {
            {layer.linear.weights(), Signal::in(output, DType::f16, kRows, kOut, 0)},
            {layer.linear.weights(), Signal::in(second, DType::f16, kRows, kOut, 0)}};
        runtime::CommandBuffer commands = gpu.begin("refused");
        projections.encode(commands, "012", pair, x);
    });
    const std::string mixed = refusal([&] {
        const Rank26Projections::Use both[] = {{kIn, kOut, DType::f16, 2},
                                               {kIn, kIn, DType::f16, 2}};
        const Rank26Projections pairs(gpu, kernels, both, kRows, 32, kLayouts);
        const Layer square = make_layer(gpu, kernels, kIn, kIn, true, true);
        const Rank26Projections::Layer pair[] = {
            {layer.linear.weights(), Signal::in(output, DType::f16, kRows, kOut, 0)},
            {square.linear.weights(), Signal::in(second, DType::f16, kRows, kIn, 0)}};
        runtime::CommandBuffer commands = gpu.begin("refused");
        pairs.encode(commands, "012", pair, x);
    });
    KINOMTL_EXPECT(says(wrong_output, "it was not built for 128 to 256 features into F32 rows") &&
                       says(wider, "it was not built for 256 to 256 features into F16 rows") &&
                       says(lone_gate, "a gate and a residual come together") &&
                       says(not_kn, "must be in the kn layout") &&
                       says(no_use, "layout 102 takes none of the calls") &&
                       says(too_many, "into F16 rows through layout 012 in calls of 2 layers") &&
                       says(mixed, "a call's layers share their widths"),
                   "a call it was not built for, its output's type or its widths, a gate without "
                   "a residual, a layer not in the kn layout, a layout that takes no call, more "
                   "layers than its use's and layers of other widths (" +
                       wrong_output + "; " + wider + "; " + lone_gate + "; " + not_kn + "; " +
                       no_use + "; " + too_many + "; " + mixed + ")");
}

void check_storage_refusals(runtime::Gpu& gpu, const kernels::ProductKernels& kernels) {
    constexpr std::int64_t in = 128, out = 256, rows = 2;
    const auto storage = [&](std::size_t bytes) {
        return gpu.new_buffer(bytes, runtime::Storage::gpu_only, runtime::Residency::activations,
                              "projection refusal proof");
    };
    const Buffer source = storage(in * out * 2);
    const auto weight = runtime::view(source, DType::f16, {out, in});
    const Linear linear(gpu, kernels, weight, nullptr, {Linear::Layout::kn, 1}, "projection");
    const Linear short_linear(gpu, kernels, runtime::view(source, DType::f16, {out, in / 2}),
                              nullptr, {Linear::Layout::kn, 1}, "short projection");
    const Linear nk(gpu, kernels, weight, nullptr, {Linear::Layout::nk, 1}, "swapped projection");
    kernels::WeightLayout layout;
    layout.depth = in;
    layout.columns = out;
    layout.stride_n = in;
    layout.stride_k = 1;
    layout.slot_taps = {0};
    const kernels::ProductWeights f32(gpu, kernels, weight, layout, DType::f32, nullptr,
                                      "F32 projection");
    layout.transposed = true;
    const kernels::ProductWeights transposed(gpu, kernels, weight, layout, DType::f16, nullptr,
                                             "transposed projection");
    const Rank26Projections::Use uses[] = {{in, out, DType::f16}, {in, out, DType::f32}};
    const Rank26Projections projections(gpu, kernels, uses, rows, rows, kLayouts);
    const Buffer input = storage(rows * in * 2 + 16);
    const Buffer output = storage(rows * out * 4 + 16);
    const Buffer gate = storage(out * 4 + 16);
    const Signal x = Signal::in(input, DType::f16, rows, in);
    const auto refused = [](const char* behavior, const auto& body) {
        test::expect_refused(body, std::string("rank-26 projection: ") + behavior);
    };
    for (const DType dtype : {DType::f16, DType::f32}) {
        const Signal y = Signal::in(output, dtype, rows, out);
        const auto encode = [&](const kernels::LinearWeights& w, const Signal& input_signal,
                                const Signal& result, std::uint64_t g = 0,
                                const Signal* residual = nullptr) {
            // Only admission is under test. Even a mistakenly accepted call is abandoned;
            // neither the unprepared weights nor the malformed views can reach the GPU.
            runtime::CommandBuffer commands = gpu.begin("projection refusal");
            projections.encode(commands, "012", w, input_signal, result, g, residual);
        };
        encode(linear.weights(), x, y, gate.gpu_address(), &y);
        Signal bad_input = x;
        bad_input.address += 2;
        refused("scalar-only input alignment", [&] { encode(linear.weights(), bad_input, y); });
        bad_input = x;
        bad_input.address = 0;
        refused("nonempty input at a null address",
                [&] { encode(linear.weights(), bad_input, y); });
        Signal bad_output = y;
        bad_output.address += runtime::dtype_size(dtype);
        refused("scalar-only output alignment", [&] { encode(linear.weights(), x, bad_output); });
        refused("scalar-only residual alignment",
                [&] { encode(linear.weights(), x, y, gate.gpu_address(), &bad_output); });
        refused("scalar-only gate alignment",
                [&] { encode(linear.weights(), x, y, gate.gpu_address() + 4, &y); });
        bad_output = y;
        bad_output.address = 0;
        refused("nonempty output at a null address",
                [&] { encode(linear.weights(), x, bad_output); });
        refused("nonempty residual at a null address",
                [&] { encode(linear.weights(), x, y, gate.gpu_address(), &bad_output); });
        bad_output = y;
        bad_output.address = x.address;
        refused("an output aliased to the input", [&] { encode(linear.weights(), x, bad_output); });
        Signal negative = x;
        negative.length = -1;
        bad_output = y;
        bad_output.length = -1;
        refused("negative row metadata", [&] { encode(linear.weights(), negative, bad_output); });
        negative.length = 0;
        bad_output.length = 0;
        encode(linear.weights(), negative, bad_output);
        if (dtype == DType::f16) {
            kernels::LinearWeights malformed = linear.weights();
            malformed.storage = short_linear.weights().storage;
            refused("prepared weights shorter than their declared input width",
                    [&] { encode(malformed, x, y); });
            malformed.storage = nk.weights().storage;
            refused("prepared weights with swapped extents at the same byte length",
                    [&] { encode(malformed, x, y); });
            malformed.storage = &transposed;
            refused("transposed storage with matching extents and byte length",
                    [&] { encode(malformed, x, y); });
            malformed.storage = &f32;
            refused("F32 prepared storage declared as F16", [&] { encode(malformed, x, y); });
        }
    }
}

}  // namespace

int main() {
    return test::run("rank26_projection", [] {
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        check_exact(gpu, kernels);
        check_rule();
        check_rule_encode(gpu, kernels);
        check_own_rows(gpu, kernels);
        check_layers(gpu, kernels);
        check_refusals(gpu, kernels);
        check_storage_refusals(gpu, kernels);
    });
}
