#include "engine/models/ltx2/kernels/rank26_projection.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/rank26_scheme.h"
#include "engine/kernels/rank26_scheme.hpp"
#include "engine/models/ltx2/kernels/rank26_projection.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::LinearLayout;
using kernels::LinearWeights;
using kernels::ProductKernels;
using kernels::u32;
using runtime::Signal;
namespace r26p = rank26_projection;
namespace scheme = kernels::rank26_scheme;
using runtime::DType;

constexpr std::uint32_t kThreads = r26p::kThreadgroup;
constexpr int kRank = scheme::kRank;

constexpr Require require("rank-26 projection: ");

// For each kind of projection, the rows from which a layout runs fastest (Rank26Projections::
// layout() states the measurements).
struct Step {
    std::int64_t rows;
    std::string_view axes;
};
constexpr Step kSquare[] = {{512, "012"}, {3072, "102"}};
constexpr Step kNarrowing[] = {{512, "012"}, {4096, "120"}};
constexpr Step kWidening[] = {{4096, "102"}};

std::span<const Step> steps(std::int64_t in, std::int64_t out) noexcept {
    if (in == out) {
        return kSquare;
    }
    return in > out ? std::span<const Step>(kNarrowing) : std::span<const Step>(kWidening);
}

}  // namespace

Rank26Projections::Grid Rank26Projections::grid(std::string_view axes) {
    if (axes == "012") {
        return {2, 4, 4};  // the catalog's own tables
    }
    if (axes == "102") {
        return {scheme::kM102, scheme::kK102, scheme::kN102};
    }
    if (axes == "120") {
        return {scheme::kM120, scheme::kK120, scheme::kN120};
    }
    throw Error("rank-26 projection: no axis layout '" + std::string(axes) + "'");
}

bool Rank26Projections::supports(std::string_view axes, std::int64_t in, std::int64_t out) {
    const Grid g = grid(axes);
    return in > 0 && out > 0 && in % (g.k * 32) == 0 && out % (g.n * 32) == 0;
}

std::string_view Rank26Projections::layout(std::int64_t in, std::int64_t out, std::int64_t rows) {
    std::string_view chosen;
    for (const Step& step : steps(in, out)) {
        if (rows >= step.rows) {
            chosen = step.axes;
        }
    }
    return !chosen.empty() && supports(chosen, in, out) ? chosen : std::string_view();
}

Rank26Projections::Rank26Projections(runtime::Gpu& gpu, const ProductKernels& kernels,
                                     std::span<const Use> uses, std::int64_t max_rows,
                                     std::int64_t chunk_rows,
                                     std::span<const std::string_view> layouts)
    : kernels_(kernels), chunk_rows_(chunk_rows), uses_(uses.begin(), uses.end()) {
    require(chunk_rows > 0, "a chunk needs rows, not " + std::to_string(chunk_rows));
    require(max_rows > 0, "the calls need rows, not " + std::to_string(max_rows));
    // Chunks no longer than the calls' rows.
    chunk_rows_ = std::min(chunk_rows, max_rows);
    std::int64_t weight_bytes = 0, left_bytes = 0, product_bytes = 0;
    for (const Use& use : uses) {
        require(use.output == DType::f16 || use.output == DType::f32,
                "the output is F16 or F32, not " + std::string(runtime::dtype_name(use.output)));
        require(use.layers >= 1, "a use needs a layer, not " + std::to_string(use.layers));
        std::vector<std::string_view> chosen;
        if (layouts.empty()) {
            for (const Step& step : steps(use.in, use.out)) {
                if (step.rows <= max_rows && supports(step.axes, use.in, use.out)) {
                    chosen.push_back(step.axes);
                }
            }
        } else {
            for (const std::string_view axes : layouts) {
                if (supports(axes, use.in, use.out)) {
                    chosen.push_back(axes);
                }
            }
        }
        for (const std::string_view axes : chosen) {
            auto entry = std::find_if(layouts_.begin(), layouts_.end(),
                                      [&](const Layout& layout) { return layout.axes == axes; });
            if (entry == layouts_.end()) {
                Layout added;
                added.axes = std::string(axes);
                added.grid = grid(axes);
                layouts_.push_back(std::move(added));
                entry = layouts_.end() - 1;
            }
            entry->outputs[use.output == DType::f32 ? 1 : 0] = true;
            const Grid& g = entry->grid;
            const std::int64_t kb = use.in / g.k, nb = use.out / g.n;
            const std::int64_t block_rows = chunk_rows_ / g.m + (chunk_rows_ % g.m != 0);
            const auto weights = kernels::checked_product({kRank, kb, nb}, "rank-26 weights");
            const auto left =
                kernels::checked_product({kRank, block_rows, kb}, "rank-26 left forms");
            const auto products =
                kernels::checked_product({kRank, block_rows, nb}, "rank-26 products");
            (void)u32(kernels::checked_product({kRank - 1, kb, nb}, "rank-26 weight offset"),
                      "rank-26 weight offset");
            (void)u32(
                kernels::checked_product({kRank - 1, block_rows, nb}, "rank-26 product offset"),
                "rank-26 product offset");
            (void)kernels::i32(
                kernels::checked_product({kRank - 1, block_rows, kb}, "rank-26 form offset"),
                "rank-26 form offset");
            weight_bytes = std::max(
                weight_bytes, kernels::checked_product({use.layers, weights, 2}, "weight bytes"));
            left_bytes =
                std::max(left_bytes, kernels::checked_product({left, 2}, "left-form bytes"));
            product_bytes =
                std::max(product_bytes, kernels::checked_product({products, 4}, "product bytes"));
        }
    }
    for (const std::string_view axes : layouts) {
        require(find(axes) != nullptr,
                "layout " + std::string(axes) + " takes none of the calls it was asked to build");
    }
    if (layouts_.empty()) {
        return;
    }
    // Every layout's forms' and combines' pipelines, built at once; the names and constants
    // stay put while they build.
    std::vector<std::string> names;
    std::vector<std::array<runtime::FunctionConstant, 2>> constants;
    names.reserve(layouts_.size() * 4);
    constants.reserve(4);
    for (const std::uint32_t bias : {0u, 1u}) {
        for (const std::uint32_t accumulate : {0u, 1u}) {
            constants.push_back(
                {{{r26p::kBiasConstant, bias}, {r26p::kAccumulateConstant, accumulate}}});
        }
    }
    for (const Layout& entry : layouts_) {
        names.push_back("kinomtl_r26p_left_forms_" + entry.axes);
        names.push_back("kinomtl_r26p_weight_forms_" + entry.axes);
        names.push_back("kinomtl_r26p_combine_" + entry.axes);
        names.push_back("kinomtl_r26p_combine_f32_" + entry.axes);
    }
    std::vector<runtime::PipelineRequest> requests;
    for (std::size_t i = 0; i < layouts_.size(); ++i) {
        Layout& entry = layouts_[i];
        requests.push_back({&entry.left_forms, names[4 * i]});
        requests.push_back({&entry.weight_forms, names[4 * i + 1]});
        for (const int f32 : {0, 1}) {
            if (!entry.outputs[f32]) {
                continue;
            }
            for (const std::uint32_t bias : {0u, 1u}) {
                for (const std::uint32_t accumulate : {0u, 1u}) {
                    requests.push_back({&entry.combine[f32][bias][accumulate],
                                        names[4 * i + 2 + static_cast<std::size_t>(f32)],
                                        constants[bias * 2 + accumulate]});
                }
            }
        }
    }
    gpu.library("ltx2_rank26_projection").build(requests);
    const auto scratch = [&](std::int64_t bytes, const char* label) {
        return gpu.new_buffer(static_cast<std::size_t>(bytes), runtime::Storage::gpu_only,
                              runtime::Residency::activations, label);
    };
    weight_forms_ = scratch(weight_bytes, "rank-26 projection weight forms");
    left_ = scratch(kernels::checked_product({2, left_bytes}, "double-buffered left forms"),
                    "rank-26 projection left forms");
    products_ = scratch(kernels::checked_product({2, product_bytes}, "double-buffered products"),
                        "rank-26 projection products");
    left_bytes_ = left_bytes;
    product_bytes_ = product_bytes;
}

std::size_t Rank26Projections::scratch_bytes() const noexcept {
    return weight_forms_.size() + left_.size() + products_.size();
}

const Rank26Projections::Layout* Rank26Projections::find(std::string_view axes) const noexcept {
    for (const Layout& layout : layouts_) {
        if (layout.axes == axes) {
            return &layout;
        }
    }
    return nullptr;
}

void Rank26Projections::build_for(std::string_view axes, std::int64_t in, std::int64_t out) const {
    require(find(axes) != nullptr && supports(axes, in, out),
            "it was not built for layout " + std::string(axes) + " of " + std::to_string(in) +
                " to " + std::to_string(out) + " features");
    build_for(kernels_, axes, in, out);
}

void Rank26Projections::build_for(const ProductKernels& kernels, std::string_view axes,
                                  std::int64_t in, std::int64_t out) {
    // encode()'s block products: kn weight forms, in / k to out / n per block.
    const Grid g = grid(axes);
    (void)kernels::rank26_products_pipeline(kernels, in / g.k, out / g.n, false);
}

bool Rank26Projections::encode(runtime::CommandBuffer& commands, std::span<const Layer> layers,
                               const Signal& input) const {
    require(!layers.empty() && layers.front().weights.storage != nullptr, "a call needs a layer");
    require(input.length >= 0, "a call's row count cannot be negative");
    const LinearWeights& first = layers.front().weights;
    const std::string_view axes = layout(first.in, first.out, input.length);
    if (axes.empty()) {
        return false;
    }
    encode(commands, axes, layers, input);
    return true;
}

bool Rank26Projections::encode(runtime::CommandBuffer& commands, const LinearWeights& weights,
                               const Signal& input, const Signal& output, std::uint64_t gate,
                               const Signal* residual) const {
    const Layer layer{weights, output, gate, residual};
    return encode(commands, std::span<const Layer>(&layer, 1), input);
}

void Rank26Projections::encode(runtime::CommandBuffer& commands, std::string_view axes,
                               const LinearWeights& weights, const Signal& input,
                               const Signal& output, std::uint64_t gate,
                               const Signal* residual) const {
    const Layer layer{weights, output, gate, residual};
    encode(commands, axes, std::span<const Layer>(&layer, 1), input);
}

void Rank26Projections::encode(runtime::CommandBuffer& commands, std::string_view axes,
                               std::span<const Layer> layers, const Signal& input) const {
    require(!layers.empty() && layers.front().weights.storage != nullptr, "a call needs a layer");
    const auto count = static_cast<std::int64_t>(layers.size());
    const std::int64_t in = layers.front().weights.in;
    const std::int64_t out = layers.front().weights.out;
    const Layout* entry = find(axes);
    for (const Layer& layer : layers) {
        require(layer.weights.storage != nullptr, "a call's layer needs its weights");
        const LinearWeights& linear = layer.weights;
        linear.validate();
        const Signal& output = layer.output;
        const bool f32 = output.dtype == DType::f32;
        const bool known = std::any_of(uses_.begin(), uses_.end(), [&](const Use& use) {
            return use.in == linear.in && use.out == linear.out && use.output == output.dtype &&
                   use.layers >= count;
        });
        require(entry != nullptr && known && entry->outputs[f32 ? 1 : 0] &&
                    supports(axes, linear.in, linear.out),
                "it was not built for " + std::to_string(linear.in) + " to " +
                    std::to_string(linear.out) + " features into " +
                    std::string(runtime::dtype_name(output.dtype)) + " rows through layout " +
                    std::string(axes) +
                    (count > 1 ? " in calls of " + std::to_string(count) + " layers" : ""));
        require(linear.in == in && linear.out == out,
                "a call's layers share their widths, not " + std::to_string(in) + " to " +
                    std::to_string(out) + " and " + std::to_string(linear.in) + " to " +
                    std::to_string(linear.out));
        require(linear.layout == LinearLayout::kn,
                std::string(linear.label) + " must be in the kn layout");
        require(input.length >= 0 && input.dtype == DType::f16 && input.channels == in &&
                    input.address % 8 == 0 && (input.length == 0 || input.address != 0),
                "the input must be 8-byte aligned F16 [rows, " + std::to_string(in) + "], not " +
                    input.describe());
        const std::uint64_t alignment = f32 ? 16 : 8;
        require(output.channels == out && output.length == input.length &&
                    output.address % alignment == 0 && output.address != input.address &&
                    (input.length == 0 || output.address != 0),
                "the output must be " + std::to_string(alignment) + "-byte aligned [" +
                    std::to_string(input.length) + ", " + std::to_string(out) +
                    "], apart from the input, not " + output.describe());
        require((layer.gate != 0) == (layer.residual != nullptr),
                "a gate and a residual come together");
        require(layer.residual == nullptr ||
                    (layer.residual->dtype == output.dtype && layer.residual->channels == out &&
                     layer.residual->length == input.length &&
                     layer.residual->address % alignment == 0 &&
                     (input.length == 0 || layer.residual->address != 0)),
                "a residual must be laid out as the output");
        require(layer.gate % 16 == 0, "the gate must be a 16-byte aligned GPU address");
        kernels::checked_product(
            {input.length, out, static_cast<std::int64_t>(runtime::dtype_size(output.dtype))},
            "rank-26 output bytes");
    }
    const std::int64_t rows = input.length;
    if (rows == 0) {
        return;
    }
    kernels::checked_product({rows, in, 2}, "rank-26 input bytes");
    const Grid& g = entry->grid;
    const std::int64_t kb = in / g.k, nb = out / g.n;
    const std::uint64_t weight_stride = static_cast<std::uint64_t>(kRank * kb * nb * 2);
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(in) * 2;
    require(rows > 0, "a call's row count cannot be negative");
    const std::int64_t chunks = rows / chunk_rows_ + (rows % chunk_rows_ != 0);
    const std::int64_t steps = kernels::checked_product({chunks, count}, "rank-26 step count");
    const auto chunk_rows = [&](std::int64_t c) {
        return std::min(chunk_rows_, rows - c * chunk_rows_);
    };
    const auto block_rows_of = [&](std::int64_t c) {
        const std::int64_t n = chunk_rows(c);
        return n / g.m + (n % g.m != 0);
    };
    // Two buffers each: chunk c's left forms in buffer c % 2, step s's products in s % 2.
    const auto left_at = [&](std::int64_t c) {
        return left_.gpu_address() + static_cast<std::uint64_t>((c % 2) * left_bytes_);
    };
    const auto products_at = [&](std::int64_t s) {
        return products_.gpu_address() + static_cast<std::uint64_t>((s % 2) * product_bytes_);
    };

    const auto encode_left = [&](std::int64_t c) {
        const std::int64_t block_rows = block_rows_of(c);
        const r26p::LeftParams left{u32(chunk_rows(c), "a chunk's rows"),
                                    u32(block_rows, "a block's rows"), u32(kb, "a block's columns"),
                                    u32(in, "the input's row stride")};
        commands.bind(r26p::kSource,
                      input.address + static_cast<std::uint64_t>(c * chunk_rows_) * row_bytes);
        commands.bind(r26p::kForms, left_at(c));
        commands.bind_constant(r26p::kParams, left);
        commands.dispatch(entry->left_forms,
                          kernels::rank26_groups(kb / 4, block_rows, kThreads, "left forms"),
                          {kThreads, 1, 1});
    };
    // Step s is chunk s / count's products and combine for layer s % count, the products behind
    // the barrier encode_product places first.
    const auto encode_products = [&](std::int64_t s) {
        const std::int64_t c = s / count, layer = s % count;
        kernels::encode_rank26_products(
            kernels_, commands, left_at(c),
            weight_forms_.gpu_address() + static_cast<std::uint64_t>(layer) * weight_stride,
            products_at(s), block_rows_of(c), kb, nb, false);
    };
    const auto encode_combine = [&](std::int64_t s) {
        const std::int64_t c = s / count;
        const Layer& layer = layers[static_cast<std::size_t>(s % count)];
        const bool f32 = layer.output.dtype == DType::f32;
        const std::uint64_t bias = layer.weights.bias();
        const runtime::Pipeline& combine =
            entry->combine[f32 ? 1 : 0][bias != 0 ? 1 : 0][layer.gate != 0 ? 1 : 0];
        const std::int64_t block_rows = block_rows_of(c);
        const r26p::CombineParams params{
            u32(chunk_rows(c), "a chunk's rows"), u32(block_rows, "a block's rows"),
            u32(nb, "a block's columns"), u32(out, "the output's row stride")};
        const std::uint64_t at = static_cast<std::uint64_t>(c * chunk_rows_ * out) *
                                 runtime::dtype_size(layer.output.dtype);
        const std::uint64_t written = layer.output.address + at;
        commands.bind(r26p::kProducts, products_at(s));
        commands.bind(r26p::kOutput, written);
        // Unused slots still need an address the kernel never reads; the output's will do.
        commands.bind(r26p::kBias, bias != 0 ? bias : written);
        commands.bind(r26p::kGate, layer.gate != 0 ? layer.gate : written);
        commands.bind(r26p::kResidual,
                      layer.residual != nullptr ? layer.residual->address + at : written);
        commands.bind_constant(r26p::kParams, params);
        commands.dispatch(
            combine, kernels::rank26_groups(nb / 4, block_rows, kThreads, "the output combine"),
            {kThreads, 1, 1});
    };

    // Each layer's weight forms beside the first chunk's left forms.
    const r26p::WeightParams weight{u32(kb, "a weight block's rows"),
                                    u32(nb, "a weight block's columns"),
                                    u32(out, "the weight's row stride")};
    commands.barrier();
    for (std::int64_t l = 0; l < count; ++l) {
        const LinearWeights& linear = layers[static_cast<std::size_t>(l)].weights;
        commands.bind(r26p::kSource, linear.address() + std::uint64_t{linear.block_offset(0)} * 2);
        commands.bind(r26p::kForms,
                      weight_forms_.gpu_address() + static_cast<std::uint64_t>(l) * weight_stride);
        commands.bind_constant(r26p::kParams, weight);
        commands.dispatch(entry->weight_forms,
                          kernels::rank26_groups(nb / 4, kb, kThreads, "weight forms"),
                          {kThreads, 1, 1});
    }
    encode_left(0);
    // Each step's products behind a barrier, then beside them the next chunk's left forms (on
    // its chunk's first step) and the previous step's combine: neither touches what the products
    // read or write, and what each overwrites was last read before that barrier.
    for (std::int64_t s = 0; s < steps; ++s) {
        encode_products(s);
        const std::int64_t c = s / count;
        if (s % count == 0 && c + 1 < chunks) {
            encode_left(c + 1);
        }
        if (s > 0) {
            encode_combine(s - 1);
        }
    }
    commands.barrier();
    encode_combine(steps - 1);
}

}  // namespace kinomtl::ltx2
