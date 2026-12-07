// Attention on a capture: one call on a safetensors file's `query`, `key` and `value`, F16
// [1, tokens, heads * 128] or [tokens, heads * 128], routed sparse attention along the Morton order
// of the grid its metadata names ("grid": "F,H,W"), timed over rounds, on the GPU and by the wall
// clock, with each kernel's GPU time over --profile-rounds more calls; and, with --output, the
// call's output written as `out` for comparisons. With --attention dense, the dense attention
// instead, which needs no grid: heads of --head-dim, 128 or 64, and keys and values of their own
// token count, so a capture serves cross-attention too. With --attention neighborhood, heads of 64
// attend over the window the metadata names ("window": "F,H,W") on its grid; --over-queries writes
// the output over the queries, which the bench restores from a GPU copy before each call, in a
// commit of its own outside the timings.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/attention.hpp"
#include "engine/kernels/neighborhood_attention.hpp"
#include "engine/kernels/sparse_attention.hpp"
#include "engine/kernels/values.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/program.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/print.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;
using runtime::TensorView;
constexpr Require require("attention benchmark: ");

enum class Attention { sparse, dense, neighborhood };

// Three positive sides, "F,H,W", that the capture's metadata names under `key`.
std::vector<std::int64_t> sides_of(const runtime::SafetensorsFile& file, const std::string& key) {
    const auto found = file.metadata().find(key);
    require(found != file.metadata().end(), "the capture's metadata names no " + key);
    std::vector<std::int64_t> sides;
    std::string_view rest = found->second;
    while (!rest.empty()) {
        const std::size_t comma = rest.find(',');
        const auto side = text::integer_text(rest.substr(0, comma));
        require(side && *side > 0,
                "the " + key + " must be three positive sides, not " + found->second);
        sides.push_back(*side);
        rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
    }
    require(sides.size() == 3,
            "the " + key + " must be three positive sides, not " + found->second);
    return sides;
}

// A tensor of the capture copied into a buffer of its own, as [tokens, width], its leading 1
// dropped. A capture written by MLX can hold tensors at offsets the kernels' 8-byte reads cannot
// take in place.
runtime::Buffer copy_of(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                        std::string_view name) {
    return runtime::copy_to_buffer(gpu, file, file.tensor(name), runtime::Residency::activations);
}

TensorView rows_of(const runtime::Buffer& buffer, const runtime::TensorInfo& tensor) {
    const std::vector<std::int64_t>& shape = tensor.shape;
    require(
        (shape.size() == 2 || (shape.size() == 3 && shape[0] == 1)) && tensor.dtype == DType::f16,
        "the capture's tensors must be F16 [1, tokens, width] or [tokens, width]");
    return runtime::view(buffer, DType::f16, {shape[shape.size() - 2], shape.back()});
}

// KinoMTL's refinement names: off, routing, first-order, all.
std::string refinement_name(const kernels::SparseAttentionCall& request) {
    if (request.error_routing) {
        return request.first_order ? "all" : "routing";
    }
    return request.first_order ? "first-order" : "off";
}

double median(std::vector<double> values) {
    std::ranges::sort(values);
    return values[values.size() / 2];
}

void run(const std::filesystem::path& path, const kernels::SparseAttentionCall& request,
         Attention kind, int dense_head_dim, bool over_queries, int rounds, int profile_rounds,
         const std::optional<std::filesystem::path>& output) {
    const bool dense = kind == Attention::dense;
    const bool neighborhood = kind == Attention::neighborhood;
    const std::int64_t head_dim = neighborhood ? 64 : (dense ? dense_head_dim : 128);
    runtime::Gpu gpu;
    const runtime::SafetensorsFile file(path);
    const runtime::Buffer query = copy_of(gpu, file, "query");
    const runtime::Buffer key = copy_of(gpu, file, "key");
    const runtime::Buffer value = copy_of(gpu, file, "value");
    const TensorView q = rows_of(query, file.tensor("query"));
    const TensorView k = rows_of(key, file.tensor("key"));
    const TensorView v = rows_of(value, file.tensor("value"));
    require(q.rank == 2 && q.dim(1) % head_dim == 0, "the query must be [tokens, heads * " +
                                                         std::to_string(head_dim) + "], not " +
                                                         q.describe());
    const std::int64_t tokens = q.dim(0), width = q.dim(1);
    const int heads = static_cast<int>(width / head_dim);
    // Dense attention takes no grid; its keys and values may hold another token count.
    const std::vector<std::int64_t> grid =
        dense ? std::vector<std::int64_t>{1, 1, tokens} : sides_of(file, "grid");
    require(!over_queries || neighborhood, "only neighborhood attention writes over the queries");

    // Each attention is made only for the calls it takes: their pipelines need its head width.
    std::optional<kernels::SparseAttention> attention;
    std::optional<kernels::DenseAttention> dense_attention;
    std::optional<kernels::SparseAttentionScratch> scratch;
    std::optional<kernels::NeighborhoodAttention> neighborhood_attention;
    kernels::Extents3 grid3{grid[0], grid[1], grid[2]};
    if (neighborhood) {
        const std::vector<std::int64_t> window = sides_of(file, "window");
        neighborhood_attention.emplace(gpu, heads,
                                       kernels::Extents3{window[0], window[1], window[2]});
    } else if (dense) {
        dense_attention.emplace(gpu, heads, dense_head_dim);
    } else {
        attention.emplace(gpu, heads);
        scratch.emplace(gpu, tokens, heads, request.first_order);
    }
    // The queries as the capture holds them, restored on the GPU before each call over them.
    const kernels::ValueKernels value_kernels(gpu);
    const runtime::Buffer pristine_buffer = runtime::shared_buffer(
        gpu, over_queries ? query.size() : 0, runtime::Residency::activations, "queries");
    const TensorView pristine =
        over_queries ? runtime::view(pristine_buffer, DType::f16, {tokens, width}) : q;
    const auto restore_queries = [&] {
        runtime::CommandBuffer commands = gpu.begin("attention queries restored");
        kernels::encode_map(value_kernels, commands, pristine, q);
        gpu.wait(gpu.commit(commands));
    };
    if (over_queries) {
        runtime::CommandBuffer commands = gpu.begin("attention queries kept");
        kernels::encode_map(value_kernels, commands, q, pristine);
        gpu.wait(gpu.commit(commands));
    }
    const runtime::Buffer order_buffer = runtime::shared_buffer(
        gpu, static_cast<std::size_t>(tokens) * 4, runtime::Residency::activations, "order");
    const runtime::Buffer out_buffer = runtime::shared_buffer(
        gpu, static_cast<std::size_t>(tokens * width) * 2, runtime::Residency::activations, "out");
    const TensorView order = runtime::view(order_buffer, DType::u32, {tokens});
    const TensorView out =
        over_queries ? q : runtime::view(out_buffer, DType::f16, {tokens, width});
    if (attention) {
        runtime::CommandBuffer commands = gpu.begin("sparse attention order");
        attention->encode_order(commands, order, grid[0], grid[1], grid[2]);
        gpu.wait(gpu.commit(commands));
    }
    // One call, its wall clock from encoding to completion, the queries restored first when the
    // output goes over them.
    const auto call = [&](const char* label) {
        if (over_queries) {
            restore_queries();
        }
        const auto start = std::chrono::steady_clock::now();
        runtime::CommandBuffer commands = gpu.begin(label);
        if (neighborhood) {
            neighborhood_attention->encode(commands, q, k, v, out, grid3);
        } else if (dense) {
            dense_attention->encode(commands, q, k, v, out);
        } else {
            attention->encode(commands, q, k, v, order, out, request, *scratch);
        }
        gpu.wait(gpu.commit(commands));
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    // The first call warms the GPU; the timed rounds run without per-dispatch timestamps, which
    // slow a call slightly, and more rounds with them give each kernel's share.
    call("attention warm-up");
    gpu.set_timing(true);
    std::vector<double> seconds;
    std::vector<double> wall;
    for (int round = 0; round < rounds; ++round) {
        wall.push_back(call("attention call"));
        for (const runtime::CommitTiming& timing : gpu.take_timings()) {
            if (timing.label == "attention call") {
                seconds.push_back(timing.gpu_end - timing.gpu_start);
            }
        }
    }
    gpu.set_timing(false);
    require(seconds.size() == static_cast<std::size_t>(rounds), "a round's timing is missing");
    std::map<std::string, std::vector<double>> kernels;
    gpu.set_dispatch_timing(true);
    for (int round = 0; round < profile_rounds; ++round) {
        call("attention profile");
    }
    for (const runtime::DispatchTiming& dispatch : gpu.take_dispatch_timings()) {
        kernels[dispatch.pipeline].push_back(dispatch.seconds);
    }
    gpu.set_dispatch_timing(false);

    const std::int64_t blocks = (tokens + 63) / 64;
    const double tau = request.tau;
    text::print(stdout, "attention: {}\n",
                neighborhood ? "neighborhood" : (dense ? "dense" : "sparse"));
    if (attention) {
        text::print(stdout, "refinement: {}\n", refinement_name(request));
    }
    text::print(stdout, "tokens: {:d}\nheads: {:d}\nblocks: {:d}\n", tokens, heads, blocks);
    if (dense) {
        text::print(stdout, "key_tokens: {:d}\nhead_dim: {:d}\n", k.dim(0), head_dim);
    }
    if (neighborhood_attention) {
        const kernels::Extents3 window = neighborhood_attention->window();
        text::print(stdout, "grid: {:d}x{:d}x{:d}\nwindow: {:d}x{:d}x{:d}\nkernel: {}\n", grid[0],
                    grid[1], grid[2], window.frames, window.height, window.width,
                    neighborhood_attention->kernel_for(grid3) ==
                            kernels::NeighborhoodAttention::Kernel::patches
                        ? "patches"
                        : "runs");
        text::print(stdout, "output: {}\n", over_queries ? "over the queries" : "apart");
    }
    if (attention) {
        const TensorView counts = scratch->counts(tokens);
        std::uint64_t routed = 0;
        for (std::int64_t i = 0; i < counts.numel(); ++i) {
            routed += counts.host.load<std::uint32_t>(static_cast<std::size_t>(i));
        }
        text::print(stdout, "tau: {}\n", tau);
        text::print(stdout, "routed_pairs: {:d} of {:d} ({:.2f}%)\n", routed,
                    std::int64_t{heads} * blocks * blocks,
                    100.0 * static_cast<double>(routed) /
                        static_cast<double>(std::int64_t{heads} * blocks * blocks));
        // Runs of consecutive key blocks in the routed lists: the exact pass's contiguous
        // stretches.
        const TensorView lists = scratch->lists(tokens);
        std::uint64_t runs = 0;
        for (std::int64_t row = 0; row < counts.numel(); ++row) {
            const auto count = counts.host.load<std::uint32_t>(static_cast<std::size_t>(row));
            std::int64_t previous = -2;
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::int64_t block = lists.host.load<std::uint16_t>(
                    static_cast<std::size_t>(row * blocks + std::int64_t{i}));
                runs += block != previous + 1 ? 1 : 0;
                previous = block;
            }
        }
        text::print(
            stdout, "routed_runs: {:d} ({:.2f} blocks a run)\n", runs,
            static_cast<double>(routed) / static_cast<double>(std::max<std::uint64_t>(runs, 1)));
    }
    text::print(stdout, "call_gpu_ms: median {:.3f} min {:.3f} max {:.3f} over {:d} rounds\n",
                1e3 * median(seconds), 1e3 * *std::ranges::min_element(seconds),
                1e3 * *std::ranges::max_element(seconds), rounds);
    text::print(stdout, "call_wall_ms: median {:.3f} min {:.3f} max {:.3f} over {:d} rounds\n",
                1e3 * median(wall), 1e3 * *std::ranges::min_element(wall),
                1e3 * *std::ranges::max_element(wall), rounds);
    for (const auto& [pipeline, times] : kernels) {
        text::print(stdout, "kernel_gpu_ms: {} median {:.3f}\n", pipeline, 1e3 * median(times));
    }
    if (output) {
        const auto bytes = out.host.read();
        const runtime::TensorData tensors[] = {
            {"out",
             DType::f16,
             {tokens, width},
             bytes.first(static_cast<std::size_t>(tokens * width) * 2)}};
        runtime::write_safetensors(
            *output, nullptr, tensors,
            {{"tau", std::to_string(tau)},
             {"refinement",
              neighborhood ? "neighborhood" : (dense ? "dense" : refinement_name(request))},
             {"capture", path.filename().string()}});
    }
}

}  // namespace

int main(int argc, char** raw_arguments) {
    try {
        require(argc >= 2 && argc <= 17,
                "usage: kinomtl-attention-bench CAPTURE "
                "[--attention sparse|dense|neighborhood] [--head-dim 128|64] [--over-queries] "
                "[--tau T] [--refinement R] [--rounds N] [--profile-rounds N] "
                "[--output NEW_FILE]");
        const std::span<char* const> arguments = kinomtl::program_arguments(argc, raw_arguments);
        kernels::SparseAttentionCall request;
        Attention kind = Attention::sparse;
        int dense_head_dim = 128;
        bool over_queries = false;
        int rounds = 5;
        int profile_rounds = 1;
        std::optional<std::filesystem::path> output;
        for (std::size_t index = 2; index < arguments.size(); ++index) {
            const std::string_view option(arguments[index]);
            if (option == "--over-queries") {
                over_queries = true;
                continue;
            }
            require(index + 1 < arguments.size(), std::string(option) + " needs a value");
            const std::string_view value(arguments[++index]);
            if (option == "--attention") {
                require(
                    value == "sparse" || value == "dense" || value == "neighborhood",
                    "the attention is sparse, dense or neighborhood, not " + std::string(value));
                kind = value == "dense"          ? Attention::dense
                       : value == "neighborhood" ? Attention::neighborhood
                                                 : Attention::sparse;
            } else if (option == "--head-dim") {
                require(value == "128" || value == "64",
                        "the head width is 128 or 64, not " + std::string(value));
                dense_head_dim = value == "64" ? 64 : 128;
            } else if (option == "--refinement") {
                require(value == "off" || value == "routing" || value == "first-order" ||
                            value == "all",
                        "the refinement is off, routing, first-order or all, not " +
                            std::string(value));
                request.error_routing = value == "routing" || value == "all";
                request.first_order = value == "first-order" || value == "all";
            } else if (option == "--tau") {
                const auto number = text::number_text(value);
                require(number && std::isfinite(*number), "tau must be finite");
                request.tau = *number;
            } else if (option == "--rounds") {
                const auto count = text::integer_text(value);
                require(count && *count >= 1 && *count <= 100, "rounds run from 1 to 100");
                rounds = static_cast<int>(*count);
            } else if (option == "--profile-rounds") {
                const auto count = text::integer_text(value);
                require(count && *count >= 1 && *count <= 100, "profile rounds run from 1 to 100");
                profile_rounds = static_cast<int>(*count);
            } else if (option == "--output") {
                output = std::filesystem::path(value);
            } else {
                throw Error("attention benchmark: unknown option " + std::string(option));
            }
        }
        require(dense_head_dim == 128 || kind == Attention::dense,
                "--head-dim sets the dense attention's head width");
        run(arguments[1], request, kind, dense_head_dim, over_queries, rounds, profile_rounds,
            output);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
