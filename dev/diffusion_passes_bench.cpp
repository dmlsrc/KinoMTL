// The diffusion video decoder's passes on synthetic inputs of a stage's shape, each timed over
// rounds after warm-up rounds, one JSON line each: the median, least and most GPU time of a round
// (from its commit's feedback) and its wall time from encoding to completion. Inputs are seeded
// normal draws; no weights are read.
//
//   kinomtl-diffusion-passes-bench PASS [--grid T,H,W] [--width C] [--rounds N] [--warmup N]
//       [--hidden H] [--chunk N] [--route stacked|gate] [--up-layout kn|nk] [--down-layout kn|nk]
//       [--radius PIXELS] [--segment-rows N] [--placement patches|in-order|placed|separate]
//
// PASS is one of:
//   norm            the weighted RMSNorm, rms_norm_weighted_fp32_opmath, over the grid's rows
//   norm-modulated  the weighted RMSNorm with the FP16 AdaLN modulation (ltx2::Modulate)
//   silu-mul        SiLU times up of one chunk's [chunk, 2 * hidden] gate/up product
//   silu-check      SiLU times up's error against SiLU times up in FP64 rounded once to FP16: every
//                   FP16 gate value times an up of 1, then one chunk's normal draws; the share of
//                   finite outputs that differ, and the largest difference in FP16 ulps
//   swiglu          the SwiGLU over the grid's rows, chunk by chunk, its down product adding into
//                   the rows in place: with --route stacked (the default) the gate and up
//                   products as one product of the stacked weights into F16, then SiLU times up;
//                   with --route gate the up product into F32 rows, then the gate product with
//                   SiLU and that gate in its epilogue
//   qk              the attention's queries and keys (ltx2::DiffusionQk) from the grid's rows, the
//                   Q and K weight in the --up-layout layout
//   sharpen         context sharpening of the grid (ltx2::ContextSharpening) at --radius pixels,
//                   sigma radius / 4 cells, amount 1, each thread walking --segment-rows rows (0:
//                   a whole column)
//   shuffle         a linear pixel shuffle of the grid's rows, (2, 2, 2) dropping the first frame,
//                   into --hidden channels a position (default half the width): with --placement
//                   placed (the default) its product writing each output where it lands, with
//                   --placement separate the product into rows, then a gather placing them
//   noise           the final stage's pixel noise, (1, 3, T, 4H, 4W) drawn in FP16 and stored
//                   patchified as [T * H * W, 48] rows, on --route mlx (the default) or
//                   torch-mps; with --placement in-order, the same normals in order
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/rms_norm.hpp"
#include "engine/kernels/values.hpp"
#include "engine/kernels/winograd.hpp"
#include "engine/layers/linear.hpp"
#include "engine/models/ltx2/kernels/diffusion_decoder.hpp"
#include "engine/models/ltx2/kernels/modulation.hpp"
#include "engine/runtime/clock.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/program.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/print.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;
constexpr Require require("diffusion passes benchmark: ");

struct Options {
    std::string pass;
    std::int64_t frames = 121, height = 112, width = 192;  // the stage-5 grid of 768x448x121
    std::int64_t channels = 256;
    int rounds = 10;
    int warmup = 3;
    std::int64_t hidden = 0;  // 0: four times the width
    std::int64_t chunk = 65536;
    std::string route = "stacked";
    layers::Linear::Layout up_layout = layers::Linear::Layout::nk;
    layers::Linear::Layout down_layout = layers::Linear::Layout::kn;
    double radius = 2.0;
    std::int64_t segment_rows = 0;
    bool in_order = false;
    bool separate = false;
};

std::int64_t tokens(const Options& o) { return o.frames * o.height * o.width; }

// A new GPU-only buffer of `count` values of `dtype`.
Buffer buffer(runtime::Gpu& gpu, DType dtype, std::int64_t count, std::string_view label) {
    return gpu.new_buffer(static_cast<std::size_t>(count) * runtime::dtype_size(dtype),
                          runtime::Storage::gpu_only, runtime::Residency::activations, label);
}

// Fills `count` values of `dtype` at the start of `target` with seeded normal draws, in draws of
// fewer than 2^31 values.
void fill(runtime::Gpu& gpu, const kernels::TorchMpsNormal& normal, const Buffer& target,
          DType dtype, std::int64_t count, std::uint64_t seed) {
    kernels::NoiseStream stream(normal, seed);
    constexpr std::int64_t kDraw = std::int64_t{1} << 30;
    for (std::int64_t start = 0; start < count; start += kDraw) {
        const std::int64_t n = std::min(kDraw, count - start);
        runtime::CommandBuffer commands = gpu.begin("bench fill");
        stream.normal(commands,
                      runtime::view(target, dtype, {n},
                                    static_cast<std::size_t>(start) * runtime::dtype_size(dtype)));
        gpu.wait(gpu.commit(commands));
    }
}

double median(std::vector<double> values) {
    std::ranges::sort(values);
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

// Times `encode` over the rounds after the warm-up rounds, one commit a round, and prints its line.
template <class Encode>
void time_pass(runtime::Gpu& gpu, const Options& o, std::string_view name, std::string_view shape,
               const Encode& encode) {
    for (int round = 0; round < o.warmup; ++round) {
        runtime::CommandBuffer commands = gpu.begin("bench warm-up");
        encode(commands);
        gpu.wait(gpu.commit(commands));
    }
    gpu.set_timing(true);
    std::vector<double> gpu_ms, wall_ms;
    for (int round = 0; round < o.rounds; ++round) {
        const auto start = runtime::Clock::now();
        runtime::CommandBuffer commands = gpu.begin("bench round");
        encode(commands);
        gpu.wait(gpu.commit(commands));
        wall_ms.push_back(1e3 * runtime::seconds_since(start));
        for (const runtime::CommitTiming& timing : gpu.take_timings()) {
            gpu_ms.push_back(1e3 * (timing.gpu_end - timing.gpu_start));
        }
    }
    gpu.set_timing(false);
    require(gpu_ms.size() == static_cast<std::size_t>(o.rounds), "a round's timing is missing");
    text::print(
        stdout,
        "{{\"pass\": \"{}\", \"shape\": \"{}\", \"rounds\": {:d}, \"gpu_ms\": {{\"median\": "
        "{:.3f}, \"min\": {:.3f}, \"max\": {:.3f}}}, \"wall_ms\": {{\"median\": {:.3f}, "
        "\"min\": {:.3f}, \"max\": {:.3f}}}}}\n",
        name, shape, o.rounds, median(gpu_ms), *std::ranges::min_element(gpu_ms),
        *std::ranges::max_element(gpu_ms), median(wall_ms), *std::ranges::min_element(wall_ms),
        *std::ranges::max_element(wall_ms));
}

std::string grid_text(const Options& o) {
    return std::to_string(o.frames) + "x" + std::to_string(o.height) + "x" +
           std::to_string(o.width) + "x" + std::to_string(o.channels);
}

void run_norm(runtime::Gpu& gpu, const Options& o, bool modulated) {
    const kernels::TorchMpsNormal normal(gpu);
    const std::int64_t rows = tokens(o), c = o.channels;
    const Buffer x = buffer(gpu, DType::f16, rows * c, "bench x");
    const Buffer out = buffer(gpu, DType::f16, rows * c, "bench out");
    const Buffer weight = buffer(gpu, DType::f16, c, "bench weight");
    const Buffer modulation = buffer(gpu, DType::f32, 2 * c, "bench modulation");
    fill(gpu, normal, x, DType::f16, rows * c, 1);
    fill(gpu, normal, weight, DType::f16, c, 2);
    fill(gpu, normal, modulation, DType::f32, 2 * c, 3);
    const TensorView x_view = runtime::view(x, DType::f16, {rows, c});
    const TensorView out_view = runtime::view(out, DType::f16, {rows, c});
    const TensorView weight_view = runtime::view(weight, DType::f16, {c});
    if (!modulated) {
        const kernels::RmsNormWeighted norm(gpu, static_cast<int>(c));
        time_pass(gpu, o, "norm", grid_text(o), [&](runtime::CommandBuffer& commands) {
            norm.encode(commands, x_view, weight_view, out_view, 1e-6f, 0.0f);
        });
        return;
    }
    const ltx2::Modulate modulate(gpu, static_cast<int>(c), ltx2::Modulate::Norm::rms_weighted);
    const ltx2::Modulation scale{modulation.gpu_address(), 0, 0};
    const ltx2::Modulation shift{modulation.gpu_address() + static_cast<std::uint64_t>(c) * 4, 0,
                                 0};
    time_pass(gpu, o, "norm-modulated", grid_text(o), [&](runtime::CommandBuffer& commands) {
        modulate.encode(commands, x_view, out_view, scale, shift, 1e-6f, &weight_view);
    });
}

// Rows of `channels` values of `dtype` at `address`, with no guard and no CPU view.
runtime::Signal rows_at(DType dtype, std::int64_t length, std::int64_t channels,
                        std::uint64_t address) {
    runtime::Signal signal;
    signal.dtype = dtype;
    signal.length = length;
    signal.channels = channels;
    signal.address = address;
    return signal;
}

std::int64_t hidden_of(const Options& o) { return o.hidden != 0 ? o.hidden : 4 * o.channels; }

std::string layout_name(layers::Linear::Layout layout) {
    return layout == layers::Linear::Layout::kn ? "kn" : "nk";
}

void run_silu_mul(runtime::Gpu& gpu, const Options& o) {
    const kernels::TorchMpsNormal normal(gpu);
    const kernels::ValueKernels values(gpu);
    const std::int64_t hidden = hidden_of(o);
    const Buffer gate_up = buffer(gpu, DType::f16, o.chunk * 2 * hidden, "bench gate/up");
    const Buffer out = buffer(gpu, DType::f16, o.chunk * hidden, "bench activated");
    fill(gpu, normal, gate_up, DType::f16, o.chunk * 2 * hidden, 1);
    const TensorView in_view = runtime::view(gate_up, DType::f16, {o.chunk, 2 * hidden});
    const TensorView out_view = runtime::view(out, DType::f16, {o.chunk, hidden});
    time_pass(gpu, o, "silu-mul", std::to_string(o.chunk) + "x" + std::to_string(2 * hidden),
              [&](runtime::CommandBuffer& commands) {
                  kernels::encode_silu_mul(values, commands, in_view, out_view);
              });
}

// An FP16 value's place in the order of FP16 values, so that neighbors differ by 1.
std::int64_t f16_order(_Float16 value) {
    const auto bits = std::bit_cast<std::uint16_t>(value);
    return (bits & 0x8000u) != 0 ? -std::int64_t{bits & 0x7fffu} : std::int64_t{bits};
}

// SiLU times up on `rows` rows of `hidden` from shared buffers, against FP64 rounded once.
void check_silu_mul(runtime::Gpu& gpu, const kernels::ValueKernels& values, const Buffer& gate_up,
                    const Buffer& out, std::int64_t rows, std::int64_t hidden,
                    std::string_view name) {
    runtime::CommandBuffer commands = gpu.begin("bench silu check");
    kernels::encode_silu_mul(values, commands,
                             runtime::view(gate_up, DType::f16, {rows, 2 * hidden}),
                             runtime::view(out, DType::f16, {rows, hidden}));
    gpu.wait(gpu.commit(commands));
    const runtime::HostBytes in_host = runtime::view(gate_up, DType::f16, {rows, 2 * hidden}).host;
    const runtime::HostBytes out_host = runtime::view(out, DType::f16, {rows, hidden}).host;
    std::int64_t finite = 0, differing = 0, worst = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t n = 0; n < hidden; ++n) {
            const auto at = static_cast<std::size_t>(r * 2 * hidden + n);
            const double g = static_cast<double>(in_host.load<_Float16>(at));
            const double u =
                static_cast<double>(in_host.load<_Float16>(at + static_cast<std::size_t>(hidden)));
            const auto expected = static_cast<_Float16>(g / (1.0 + std::exp(-g)) * u);
            const _Float16 got = out_host.load<_Float16>(static_cast<std::size_t>(r * hidden + n));
            if (!std::isfinite(static_cast<double>(expected))) {
                continue;
            }
            ++finite;
            const std::int64_t distance = std::abs(f16_order(got) - f16_order(expected));
            differing += distance != 0 ? 1 : 0;
            worst = std::max(worst, distance);
        }
    }
    text::print(stdout,
                "{{\"pass\": \"silu-check\", \"inputs\": \"{}\", \"finite\": {:d}, "
                "\"differing_share\": {:.6f}, \"max_ulps\": {:d}}}\n",
                name, finite, static_cast<double>(differing) / static_cast<double>(finite), worst);
}

void run_silu_check(runtime::Gpu& gpu, const Options& o) {
    const kernels::TorchMpsNormal normal(gpu);
    const kernels::ValueKernels values(gpu);
    const std::int64_t hidden = hidden_of(o);
    // Every FP16 bit pattern as a gate, the up 1.
    const std::int64_t sweep_rows = 65536 / hidden;
    require(sweep_rows * hidden == 65536, "silu-check takes a hidden width dividing 65,536");
    {
        const Buffer gate_up =
            runtime::shared_buffer(gpu, static_cast<std::size_t>(sweep_rows * 2 * hidden) * 2,
                                   runtime::Residency::activations, "bench gate/up sweep");
        const Buffer out = runtime::shared_buffer(gpu, static_cast<std::size_t>(65536) * 2,
                                                  runtime::Residency::activations, "bench sweep");
        const runtime::HostBytes host =
            runtime::view(gate_up, DType::f16, {sweep_rows, 2 * hidden}).host;
        for (std::int64_t i = 0; i < 65536; ++i) {
            const std::int64_t r = i / hidden, n = i % hidden;
            host.store(static_cast<std::size_t>(r * 2 * hidden + n),
                       std::bit_cast<_Float16>(static_cast<std::uint16_t>(i)));
            host.store(static_cast<std::size_t>(r * 2 * hidden + hidden + n), _Float16(1.0f));
        }
        check_silu_mul(gpu, values, gate_up, out, sweep_rows, hidden, "every FP16 gate, up 1");
    }
    const Buffer gate_up =
        runtime::shared_buffer(gpu, static_cast<std::size_t>(o.chunk * 2 * hidden) * 2,
                               runtime::Residency::activations, "bench gate/up");
    const Buffer out = runtime::shared_buffer(gpu, static_cast<std::size_t>(o.chunk * hidden) * 2,
                                              runtime::Residency::activations, "bench activated");
    fill(gpu, normal, gate_up, DType::f16, o.chunk * 2 * hidden, 1);
    check_silu_mul(gpu, values, gate_up, out, o.chunk, hidden, "normal draws");
}

void run_swiglu(runtime::Gpu& gpu, const Options& o) {
    const kernels::TorchMpsNormal normal(gpu);
    const kernels::ValueKernels values(gpu);
    const kernels::ProductKernels products(gpu);
    const std::int64_t rows = tokens(o), c = o.channels, hidden = hidden_of(o);
    const bool stacked = o.route == "stacked";
    require(stacked || o.route == "gate", "the route is stacked or gate, not " + o.route);
    // Weights as a checkpoint would give them, [out, in]: gate rows then up rows, then down.
    const Buffer up_weights = buffer(gpu, DType::f16, 2 * hidden * c, "bench gate and up");
    const Buffer down_weights = buffer(gpu, DType::f16, c * hidden, "bench down");
    fill(gpu, normal, up_weights, DType::f16, 2 * hidden * c, 5);
    fill(gpu, normal, down_weights, DType::f16, c * hidden, 6);
    const layers::Linear::Options up_options{.layout = o.up_layout};
    const layers::Linear::Options down_options{.layout = o.down_layout};
    const std::size_t half = static_cast<std::size_t>(hidden * c) * 2;
    std::vector<layers::Linear> linears;
    linears.reserve(3);
    if (stacked) {
        linears.emplace_back(gpu, products, runtime::view(up_weights, DType::f16, {2 * hidden, c}),
                             nullptr, up_options, "bench gate and up");
    } else {
        linears.emplace_back(gpu, products, runtime::view(up_weights, DType::f16, {hidden, c}),
                             nullptr, up_options, "bench gate");
        linears.emplace_back(gpu, products,
                             runtime::view(up_weights, DType::f16, {hidden, c}, half), nullptr,
                             up_options, "bench up");
    }
    linears.emplace_back(gpu, products, runtime::view(down_weights, DType::f16, {c, hidden}),
                         nullptr, down_options, "bench down");
    {
        runtime::CommandBuffer commands = gpu.begin("bench weights");
        for (const layers::Linear& linear : linears) {
            linear.prepare(commands);
        }
        gpu.wait(gpu.commit(commands));
    }
    const Buffer x = buffer(gpu, DType::f16, rows * c, "bench normalized");
    const Buffer residual = buffer(gpu, DType::f16, rows * c, "bench residual");
    fill(gpu, normal, x, DType::f16, rows * c, 7);
    fill(gpu, normal, residual, DType::f16, rows * c, 8);
    const std::int64_t chunk = std::min(o.chunk, rows);
    const Buffer scratch = buffer(gpu, stacked ? DType::f16 : DType::f32,
                                  chunk * (stacked ? 2 * hidden : hidden), "bench scratch");
    const Buffer activated = buffer(gpu, DType::f16, chunk * hidden, "bench activated");
    const layers::Linear& down = linears.back();
    time_pass(
        gpu, o, "swiglu",
        grid_text(o) + " hidden " + std::to_string(hidden) + " chunk " + std::to_string(chunk) +
            " " + o.route + " up " + layout_name(o.up_layout) + " down " +
            layout_name(o.down_layout),
        [&](runtime::CommandBuffer& commands) {
            for (std::int64_t start = 0; start < rows; start += chunk) {
                const std::int64_t n = std::min(chunk, rows - start);
                const std::size_t offset = static_cast<std::size_t>(start * c) * 2;
                const runtime::Signal input = rows_at(DType::f16, n, c, x.gpu_address() + offset);
                const runtime::Signal stream =
                    rows_at(DType::f16, n, c, residual.gpu_address() + offset);
                const runtime::Signal act = rows_at(DType::f16, n, hidden, activated.gpu_address());
                if (stacked) {
                    const runtime::Signal gate_up =
                        rows_at(DType::f16, n, 2 * hidden, scratch.gpu_address());
                    linears[0].encode(products, commands, input, gate_up);
                    kernels::encode_silu_mul(values, commands,
                                             runtime::view(scratch, DType::f16, {n, 2 * hidden}),
                                             runtime::view(activated, DType::f16, {n, hidden}));
                } else {
                    const runtime::Signal up =
                        rows_at(DType::f32, n, hidden, scratch.gpu_address());
                    linears[1].encode(products, commands, input, up);
                    linears[0].encode(
                        products, commands, input, act,
                        {.silu = true, .gate = scratch.gpu_address(), .gate_row_stride = hidden});
                }
                down.encode(products, commands, act, stream, {.residual = &stream});
            }
        });
}

void run_qk(runtime::Gpu& gpu, const Options& o) {
    const kernels::TorchMpsNormal normal(gpu);
    const kernels::ProductKernels products(gpu);
    const std::int64_t rows = tokens(o), c = o.channels;
    const Buffer weights = buffer(gpu, DType::f16, 2 * c * c + 2 * c + 128, "bench qk weights");
    fill(gpu, normal, weights, DType::f16, 2 * c * c + 2 * c + 128, 9);
    const TensorView bias =
        runtime::view(weights, DType::f16, {2 * c}, static_cast<std::size_t>(2 * c * c) * 2);
    const layers::Linear qk(gpu, products, runtime::view(weights, DType::f16, {2 * c, c}), &bias,
                            {.layout = o.up_layout}, "bench qk");
    {
        runtime::CommandBuffer commands = gpu.begin("bench weights");
        qk.prepare(commands);
        gpu.wait(gpu.commit(commands));
    }
    const std::size_t norms = static_cast<std::size_t>(2 * c * c + 2 * c) * 2;
    const Buffer x = buffer(gpu, DType::f16, rows * c, "bench x");
    const Buffer query = buffer(gpu, DType::f16, rows * c, "bench query");
    const Buffer key = buffer(gpu, DType::f16, rows * c, "bench key");
    fill(gpu, normal, x, DType::f16, rows * c, 10);
    const ltx2::DiffusionQk pass(gpu);
    const ltx2::DiffusionRotary rotary(gpu, o.frames, o.height, o.width);
    const ltx2::TokenGrid grid{o.frames, o.height, o.width};
    time_pass(gpu, o, "qk", grid_text(o) + " " + layout_name(o.up_layout),
              [&](runtime::CommandBuffer& commands) {
                  pass.encode(commands, runtime::view(x, DType::f16, {rows, c}), qk.weights(),
                              runtime::view(weights, DType::f16, {64}, norms),
                              runtime::view(weights, DType::f16, {64}, norms + 128), rotary, grid,
                              runtime::view(query, DType::f16, {rows, c}),
                              runtime::view(key, DType::f16, {rows, c}));
              });
}

void run_sharpen(runtime::Gpu& gpu, const Options& o) {
    const kernels::TorchMpsNormal normal(gpu);
    const std::int64_t rows = tokens(o), c = o.channels;
    const Buffer x = buffer(gpu, DType::f16, rows * c, "bench context");
    const Buffer out = buffer(gpu, DType::f16, rows * c, "bench sharpened");
    fill(gpu, normal, x, DType::f16, rows * c, 11);
    const ltx2::ContextSharpening sharpening(gpu);
    const ltx2::TokenGrid grid{o.frames, o.height, o.width};
    time_pass(gpu, o, "sharpen",
              grid_text(o) + " radius " + std::to_string(o.radius) + " segment " +
                  std::to_string(o.segment_rows),
              [&](runtime::CommandBuffer& commands) {
                  sharpening.encode(commands, runtime::view(x, DType::f16, {rows, c}), grid,
                                    runtime::view(out, DType::f16, {rows, c}), o.radius / 4.0, 1.0f,
                                    o.segment_rows);
              });
}

void run_shuffle(runtime::Gpu& gpu, const Options& o) {
    const kernels::TorchMpsNormal normal(gpu);
    const kernels::ProductKernels products(gpu);
    const kernels::ValueKernels values(gpu);
    const std::int64_t rows = tokens(o), c = o.channels;
    const std::int64_t out = o.hidden != 0 ? o.hidden : c / 2;
    const auto placement = kernels::ChannelPlacement::depth_to_space(2, 2, 2);
    const std::int64_t columns = out * placement.factor();
    const Buffer weights = buffer(gpu, DType::f16, columns * c + columns, "bench shuffle weights");
    fill(gpu, normal, weights, DType::f16, columns * c + columns, 12);
    const TensorView bias =
        runtime::view(weights, DType::f16, {columns}, static_cast<std::size_t>(columns * c) * 2);
    const layers::Linear linear(
        gpu, products, runtime::view(weights, DType::f16, {columns, c}), &bias,
        {.layout = columns > 1024 ? layers::Linear::Layout::nk : layers::Linear::Layout::kn},
        "bench shuffle");
    {
        runtime::CommandBuffer commands = gpu.begin("bench weights");
        linear.prepare(commands);
        gpu.wait(gpu.commit(commands));
    }
    const Buffer x = buffer(gpu, DType::f16, rows * c, "bench x");
    fill(gpu, normal, x, DType::f16, rows * c, 13);
    const std::int64_t placed_rows = (2 * o.frames - 1) * 4 * o.height * o.width;
    const Buffer y = buffer(gpu, DType::f16, placed_rows * out, "bench placed");
    const Buffer plain = buffer(gpu, DType::f16, o.separate ? rows * columns : 1, "bench rows");
    const kernels::product::Placement pl =
        placement.product_placement({o.frames, o.height, o.width, c}, static_cast<int>(columns));
    // The gather: placed row (f, y, x) reads stored row (token, position) of the plain product.
    std::vector<std::uint32_t> table;
    if (o.separate) {
        table.reserve(static_cast<std::size_t>(placed_rows));
        const std::int64_t height = 2 * o.height, width = 2 * o.width;
        for (std::int64_t f = 1; f < 2 * o.frames; ++f) {
            for (std::int64_t r = 0; r < height; ++r) {
                for (std::int64_t q = 0; q < width; ++q) {
                    const std::int64_t token = ((f / 2) * o.height + r / 2) * o.width + q / 2;
                    const std::int64_t position = ((f % 2) * 2 + r % 2) * 2 + q % 2;
                    table.push_back(static_cast<std::uint32_t>(token * 8 + position));
                }
            }
        }
    }
    time_pass(
        gpu, o, "shuffle",
        grid_text(o) + " to " + std::to_string(out) + (o.separate ? " separate" : " placed"),
        [&](runtime::CommandBuffer& commands) {
            if (o.separate) {
                linear.encode(products, commands, rows_at(DType::f16, rows, c, x.gpu_address()),
                              rows_at(DType::f16, rows, columns, plain.gpu_address()));
                kernels::encode_map(values, commands,
                                    runtime::view(plain, DType::f16, {rows * 8, out}),
                                    runtime::view(y, DType::f16, {placed_rows, out}), {}, table);
            } else {
                linear.encode(products, commands, rows_at(DType::f16, rows, c, x.gpu_address()),
                              rows_at(DType::f16, placed_rows, out, y.gpu_address()),
                              {.placement = &pl});
            }
        });
}

void run_noise(runtime::Gpu& gpu, const Options& o) {
    const kernels::TorchMpsNormal torch(gpu);
    const kernels::MlxNormal mlx(gpu);
    const bool keyed = o.route != "torch-mps";
    const std::int64_t rows = tokens(o);
    const Buffer out = buffer(gpu, DType::f16, rows * 48, "bench noise");
    const kernels::NoisePatches patches{3, o.frames, 4 * o.height, 4 * o.width, 4};
    const bool placed = !o.in_order;
    const kernels::NormalDraw draw{.mlx_values = DType::f16,
                                   .patches = placed ? &patches : nullptr};
    time_pass(gpu, o, "noise",
              std::to_string(o.frames) + "x" + std::to_string(4 * o.height) + "x" +
                  std::to_string(4 * o.width) + " " + (keyed ? "mlx" : "torch-mps"),
              [&](runtime::CommandBuffer& commands) {
                  kernels::NoiseStream stream =
                      keyed ? kernels::NoiseStream(mlx, 42) : kernels::NoiseStream(torch, 42);
                  stream.normal(commands,
                                placed ? runtime::view(out, DType::f16, {rows, 48})
                                       : runtime::view(out, DType::f16, {rows * 48}),
                                draw);
              });
}

std::int64_t positive(std::string_view option, std::string_view value) {
    const auto count = text::integer_text(value);
    require(count && *count > 0, std::string(option) + " takes a positive integer");
    return *count;
}

}  // namespace

int main(int argc, char** raw_arguments) {
    try {
        require(argc >= 2,
                "usage: kinomtl-diffusion-passes-bench PASS [--grid T,H,W] [--width C] "
                "[--rounds N] [--warmup N]");
        const std::span<char* const> arguments = kinomtl::program_arguments(argc, raw_arguments);
        Options o;
        o.pass = arguments[1];
        for (std::size_t index = 2; index < arguments.size(); ++index) {
            const std::string_view option(arguments[index]);
            require(index + 1 < arguments.size(), std::string(option) + " needs a value");
            const std::string_view value(arguments[++index]);
            if (option == "--grid") {
                std::int64_t* const sides[] = {&o.frames, &o.height, &o.width};
                std::string_view rest = value;
                for (std::int64_t* side : sides) {
                    const std::size_t comma = rest.find(',');
                    *side = positive("--grid", rest.substr(0, comma));
                    rest = comma == std::string_view::npos ? std::string_view()
                                                           : rest.substr(comma + 1);
                }
            } else if (option == "--width") {
                o.channels = positive(option, value);
            } else if (option == "--rounds") {
                o.rounds = static_cast<int>(std::min<std::int64_t>(positive(option, value), 100));
            } else if (option == "--warmup") {
                o.warmup = static_cast<int>(std::min<std::int64_t>(positive(option, value), 100));
            } else if (option == "--hidden") {
                o.hidden = positive(option, value);
            } else if (option == "--chunk") {
                o.chunk = positive(option, value);
            } else if (option == "--route") {
                o.route = value;
            } else if (option == "--placement") {
                require(value == "patches" || value == "in-order" || value == "placed" ||
                            value == "separate",
                        "the placement is patches, in-order, placed or separate");
                o.in_order = value == "in-order";
                o.separate = value == "separate";
            } else if (option == "--radius") {
                const auto number = text::number_text(value);
                require(number && *number > 0.0, "--radius takes a positive number");
                o.radius = *number;
            } else if (option == "--segment-rows") {
                const auto count = text::integer_text(value);
                require(count && *count >= 0, "--segment-rows takes a count");
                o.segment_rows = *count;
            } else if (option == "--up-layout" || option == "--down-layout") {
                require(value == "kn" || value == "nk", "a layout is kn or nk");
                (option == "--up-layout" ? o.up_layout : o.down_layout) =
                    value == "kn" ? layers::Linear::Layout::kn : layers::Linear::Layout::nk;
            } else {
                throw Error("diffusion passes benchmark: unknown option " + std::string(option));
            }
        }
        runtime::Gpu gpu;
        if (o.pass == "norm" || o.pass == "norm-modulated") {
            run_norm(gpu, o, o.pass == "norm-modulated");
        } else if (o.pass == "silu-mul") {
            run_silu_mul(gpu, o);
        } else if (o.pass == "silu-check") {
            run_silu_check(gpu, o);
        } else if (o.pass == "swiglu") {
            run_swiglu(gpu, o);
        } else if (o.pass == "qk") {
            run_qk(gpu, o);
        } else if (o.pass == "sharpen") {
            run_sharpen(gpu, o);
        } else if (o.pass == "shuffle") {
            run_shuffle(gpu, o);
        } else if (o.pass == "noise") {
            run_noise(gpu, o);
        } else {
            throw Error("diffusion passes benchmark: unknown pass " + o.pass);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
