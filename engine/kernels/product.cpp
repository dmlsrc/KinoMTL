#include "engine/kernels/product.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <vector>

#include "engine/kernels/counts.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace {

namespace c1 = product;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::dtype_name;
using runtime::dtype_symbol;
using runtime::FunctionConstant;
using runtime::TensorView;

constexpr std::int64_t kTile = 32;
constexpr std::int64_t kI32 = std::numeric_limits<std::int32_t>::max();

constexpr Require require("product: ");

// Encodes the tiled transpose of the [N][K] weight at `source`, its rows `stride_n` elements
// apart, into the dense [K][N] matrix at `destination` (params' depth K, columns N).
void encode_transpose(const ProductKernels& kernels, CommandBuffer& commands, DType source_dtype,
                      std::uint64_t source, DType destination_dtype, std::uint64_t destination,
                      const c1::WeightParams& params) {
    commands.barrier();
    commands.bind(c1::kWeightSource, source);
    commands.bind(c1::kWeightOutput, destination);
    commands.bind_constant(c1::kWeightParams, params);
    commands.dispatch(kernels.weights(source_dtype, destination_dtype, true),
                      {groups(params.depth, 32), groups(params.columns, 32), 1}, {32, 8, 1});
}

bool is_float(DType dtype) {
    return dtype == DType::f32 || dtype == DType::f16 || dtype == DType::bf16;
}

bool is_f8(DType dtype) { return dtype == DType::f8_e4m3 || dtype == DType::f8_e5m2; }

// A weight's source and its weights' type: BF16, F16, F32 or F8 into F16 or F32.
bool rearranges(DType source, DType destination) {
    return (is_float(source) || is_f8(source)) &&
           (destination == DType::f32 || destination == DType::f16);
}

}  // namespace

ProductKernels::ProductKernels(runtime::Gpu& gpu) : library_(&gpu.library("product")) {
    // Every weight rearrangement at once: a layer builds its own when it is made, which for a
    // model that binds its layers as it runs is inside its timed work.
    std::vector<std::function<void()>> builds;
    for (const DType source :
         {DType::bf16, DType::f16, DType::f32, DType::f8_e4m3, DType::f8_e5m2}) {
        for (const DType destination : {DType::f16, DType::f32}) {
            for (const bool transpose : {false, true}) {
                builds.emplace_back([this, source, destination, transpose] {
                    (void)weights(source, destination, transpose);
                });
            }
        }
    }
    runtime::run_concurrently(builds);
}

const runtime::Pipeline& ProductKernels::product(DType a, DType b, DType c,
                                                 const ProductEpilogue& epilogue, bool transposed_b,
                                                 const ProductWidths* widths, bool placed) const {
    require(epilogue.residuals >= 0 && epilogue.residuals <= 2,
            "a product adds at most two residuals");
    require(!(epilogue.gelu && epilogue.silu), "a product applies GELU or SiLU, not both");
    const std::string function =
        std::string(placed ? "kinomtl_product_placed_" : "kinomtl_product_") + dtype_symbol(a) +
        "_" + dtype_symbol(b) + "_" + dtype_symbol(c);
    const std::string key =
        function + (transposed_b ? " transposed" : "") + (epilogue.bias ? " bias" : "") +
        (epilogue.gelu ? " gelu" : "") + (epilogue.silu ? " silu" : "") +
        (epilogue.gate ? " gate" : "") + " residuals " + std::to_string(epilogue.residuals) +
        (epilogue.scale ? " scale" : "") + (epilogue.clip ? " clip" : "") +
        (epilogue.log ? " log" : "") + (placed ? " placed" : "") +
        (widths == nullptr
             ? std::string()
             : " widths " + std::to_string(widths->columns) + " " + std::to_string(widths->depth) +
                   " " + std::to_string(widths->a_row_stride) + " " +
                   std::to_string(widths->c_row_stride));
    return pipelines_.get(key, [&] {
        static constexpr std::string_view kSupported[] = {
            "kinomtl_product_f32_f32_f32",       "kinomtl_product_f16_f16_f32",
            "kinomtl_product_f16_f16_f16",       "kinomtl_product_f32_f16_f32",
            "kinomtl_product_f16_f32_f32",       "kinomtl_product_f32_f16_f16",
            "kinomtl_product_placed_f16_f16_f16"};
        require(std::find(std::begin(kSupported), std::end(kSupported), function) !=
                    std::end(kSupported),
                std::string("no product of ") + dtype_name(a) + " by " + dtype_name(b) + " into " +
                    dtype_name(c));
        const FunctionConstant constants[] = {
            {c1::kBiasConstant, epilogue.bias ? 1u : 0u},
            {c1::kResidualsConstant, static_cast<std::uint32_t>(epilogue.residuals)},
            {c1::kScaleConstant, epilogue.scale ? 1u : 0u},
            {c1::kClipConstant, epilogue.clip ? 1u : 0u},
            {c1::kLogConstant, epilogue.log ? 1u : 0u},
            {c1::kTransposeConstant, transposed_b ? 1u : 0u},
            {c1::kGeluConstant, epilogue.gelu ? 1u : 0u},
            {c1::kGateConstant, epilogue.gate ? 1u : 0u},
            {c1::kSiluConstant, epilogue.silu ? 1u : 0u},
            {c1::kColumnsConstant, widths == nullptr ? 0u : u32(widths->columns, "columns")},
            {c1::kDepthConstant, widths == nullptr ? 0u : u32(widths->depth, "depth")},
            {c1::kARowStrideConstant,
             widths == nullptr ? 0u : u32(widths->a_row_stride, "A's row stride")},
            {c1::kCRowStrideConstant,
             widths == nullptr ? 0u : u32(widths->c_row_stride, "C's row stride")},
            {c1::kPlacedConstant, placed ? 1u : 0u},
        };
        return library_->pipeline(function, constants);
    });
}

const runtime::Pipeline& ProductKernels::weights(DType source, DType destination,
                                                 bool transpose) const {
    const std::string function = std::string("kinomtl_product_weights_") +
                                 (transpose ? "transposed_" : "") + dtype_symbol(source) + "_" +
                                 dtype_symbol(destination);
    return pipelines_.get(function, [&] {
        require(rearranges(source, destination), std::string("no weight rearrangement from ") +
                                                     dtype_name(source) + " to " +
                                                     dtype_name(destination));
        return library_->pipeline(function);
    });
}

void encode_clear_guards(const ValueKernels& values, CommandBuffer& commands,
                         const runtime::Signal& signal) {
    if (signal.guard == 0) {
        return;
    }
    const std::size_t element = runtime::dtype_size(signal.dtype);
    const auto guard_bytes = static_cast<std::uint64_t>(checked_product(
        {signal.guard, signal.channels, static_cast<std::int64_t>(element)}, "signal guard bytes"));
    const auto row_bytes = static_cast<std::uint64_t>(checked_product(
        {signal.length, signal.channels, static_cast<std::int64_t>(element)}, "signal row bytes"));
    require(signal.address != 0 && element != 0 && signal.channels > 0 && signal.address % 4 == 0 &&
                guard_bytes % 4 == 0 && row_bytes % 4 == 0,
            "a signal's guards must be whole 32-bit words, not those of " + signal.describe());
    const std::uint32_t words = u32(static_cast<std::int64_t>(guard_bytes / 4), "guard words");
    require(
        signal.address >= guard_bytes &&
            signal.address <= std::numeric_limits<std::uint64_t>::max() - row_bytes &&
            signal.address + row_bytes <= std::numeric_limits<std::uint64_t>::max() - guard_bytes,
        "a signal's guard addresses wrap around");
    for (const std::uint64_t start : {signal.address - guard_bytes, signal.address + row_bytes}) {
        encode_fill_zero(values, commands, start, words);
    }
}

const runtime::Pipeline& product_pipeline(const ProductKernels& kernels, const ProductCall& call) {
    const ProductWidths widths{call.columns, call.depth, call.a_row_stride, call.c_row_stride};
    return kernels.product(call.a_dtype, call.b_dtype, call.c_dtype, call.epilogue,
                           call.transposed_b, call.fixed_widths ? &widths : nullptr,
                           call.placement != nullptr);
}

void encode_product(const ProductKernels& kernels, CommandBuffer& commands,
                    const ProductCall& call) {
    require(call.a != 0 && call.b != 0 && call.c != 0, "a product needs A, B and C");
    require(is_float(call.a_dtype) && is_float(call.b_dtype) && is_float(call.c_dtype),
            "a product needs floating-point operands");
    require(call.a % runtime::dtype_size(call.a_dtype) == 0 &&
                call.b % runtime::dtype_size(call.b_dtype) == 0 &&
                call.c % runtime::dtype_size(call.c_dtype) == 0 &&
                (!call.epilogue.bias || call.bias % 4 == 0) &&
                (!call.epilogue.gate || call.gate % 4 == 0) &&
                (call.epilogue.residuals < 1 ||
                 call.residual % runtime::dtype_size(call.c_dtype) == 0) &&
                (call.epilogue.residuals < 2 ||
                 call.residual2 % runtime::dtype_size(call.c_dtype) == 0),
            "product operands and epilogue inputs need scalar alignment");
    require(!call.epilogue.bias || call.bias != 0, "a product's bias is missing");
    require(call.epilogue.residuals < 1 || call.residual != 0, "a product's residual is missing");
    require(call.epilogue.residuals < 2 || call.residual2 != 0,
            "a product's second residual is missing");
    require(!call.epilogue.gate || call.gate != 0, "a product's gate is missing");
    require(call.gate_row_stride >= 0 && call.gate_row_stride <= kI32,
            "a product's gate row stride is out of range");
    require(call.rows > 0 && call.columns > 0 && call.depth > 0,
            "a product of " + std::to_string(call.rows) + " x " + std::to_string(call.depth) +
                " by " + std::to_string(call.depth) + " x " + std::to_string(call.columns) +
                " is empty");
    require(!call.groups.empty() && !call.taps.empty(), "a product needs taps");
    for (const c1::Group& group : call.groups) {
        require(group.taps >= 1 && group.first_tap <= call.taps.size() &&
                    group.taps <= call.taps.size() - group.first_tap,
                "a product's group reaches past its taps");
    }
    // matmul2d takes 32-bit extents and strides; the grid counts tiles in 32 bits.
    require(call.rows <= kI32 - kTile && call.columns <= kI32 - kTile && call.depth <= kI32 &&
                call.a_row_stride >= 0 && call.a_row_stride <= kI32 && call.c_row_stride <= kI32,
            "a product's extents exceed matmul2d's 32-bit range");
    require(call.c_row_stride >= call.columns, "a product's output rows overlap: stride " +
                                                   std::to_string(call.c_row_stride) + " for " +
                                                   std::to_string(call.columns) + " columns");
    const auto column_tiles = groups(call.columns, kTile);
    const auto row_tiles = groups(call.rows, kTile);
    // The striped kernel linearizes its tile grid in a signed 32-bit index.
    i32(checked_product({row_tiles, column_tiles}, "product tile grid"), "product tile grid");
    // The column bound above also keeps each eight-row stripe's tile count within int32.
    const c1::Params params{u32(call.rows, "rows"),
                            u32(call.columns, "columns"),
                            u32(call.depth, "depth"),
                            u32(call.a_row_stride, "A's row stride"),
                            u32(call.c_row_stride, "C's row stride"),
                            call.scale,
                            call.log_floor,
                            u32(call.gate_row_stride, "the gate's row stride")};
    const c1::Placement placement = call.placement != nullptr ? *call.placement : c1::Placement{};
    if (call.placement != nullptr) {
        const c1::Placement& pl = placement;
        require(call.groups.size() == 1 && call.groups.front().c_offset == 0 &&
                    call.epilogue.residuals == 0 && !call.epilogue.gate,
                "a placed product takes one group at offset 0, and no residual or gate");
        const std::int64_t factor =
            std::int64_t{pl.stride_t} * std::int64_t{pl.stride_h} * std::int64_t{pl.stride_w};
        require(pl.height > 0 && pl.width > 0 && pl.channels > 0 && factor > 0 &&
                    pl.drop_frames <= 1 && pl.drop_frames <= pl.stride_t - 1 &&
                    call.columns == factor * pl.channels &&
                    std::int64_t{pl.out_height} == std::int64_t{pl.height} * pl.stride_h &&
                    std::int64_t{pl.out_width} == std::int64_t{pl.width} * pl.stride_w &&
                    call.rows % (std::int64_t{pl.height} * pl.width) == 0,
                "a placement must split the " + std::to_string(call.columns) +
                    " columns into its positions and hold whole frames of " +
                    std::to_string(call.rows) + " rows");
        // The kernel counts a frame's tokens and a row of each grid in 32 bits.
        u32(std::int64_t{pl.height} * pl.width, "a placed frame's tokens");
        u32(std::int64_t{pl.out_width} * pl.channels, "a placed row's elements");
    }
    const runtime::Pipeline& pipeline = product_pipeline(kernels, call);
    commands.barrier();
    commands.bind(c1::kA, call.a);
    commands.bind(c1::kB, call.b);
    commands.bind(c1::kOutput, call.c);
    // Unused slots still need an address the kernel never reads; C's will do.
    commands.bind(c1::kBias, call.bias != 0 ? call.bias : call.c);
    commands.bind(c1::kResidual, call.residual != 0 ? call.residual : call.c);
    commands.bind(c1::kResidual2, call.residual2 != 0 ? call.residual2 : call.c);
    commands.bind(c1::kGate, call.gate != 0 ? call.gate : call.c);
    commands.bind_array(c1::kGroups, call.groups);
    commands.bind_array(c1::kTaps, call.taps);
    commands.bind_constant(c1::kParams, params);
    if (call.placement != nullptr) {
        commands.bind_constant(c1::kPlacement, placement);
    } else {
        commands.bind(c1::kPlacement, call.c);
    }
    commands.dispatch(
        pipeline,
        {column_tiles, row_tiles, u32(static_cast<std::int64_t>(call.groups.size()), "groups")},
        {32, 1, 1});
}

ProductWeights::ProductWeights(runtime::Gpu& gpu, const ProductKernels& kernels,
                               const TensorView& source, const WeightLayout& layout, DType dtype,
                               const TensorView* bias, std::string_view label, float scale)
    : kernels_(kernels),
      source_(source),
      layout_(layout),
      dtype_(dtype),
      label_(label),
      scale_(scale) {
    require(
        source.is_dense() && source.address != 0 && (is_float(source.dtype) || is_f8(source.dtype)),
        label_ + ": the weight must be dense BF16, F16, F32 or F8 on the GPU, not " +
            source.describe());
    require(dtype == DType::f32 || dtype == DType::f16,
            label_ + ": weights are kept in F32 or F16");
    require(!is_f8(source.dtype) || dtype == DType::f16, label_ + ": F8 weights are kept in F16");
    require(is_f8(source.dtype) || scale == 1.0f, label_ + ": only an F8 weight has a scale");
    require(source.address % runtime::dtype_size(source.dtype) == 0,
            label_ + ": the source weight needs scalar alignment");
    require(layout.depth > 0 && layout.columns > 0 && !layout.slot_taps.empty(),
            label_ + ": an empty weight layout");
    require(layout.input_order.empty() ||
                layout.input_order.size() == static_cast<std::size_t>(layout.depth),
            label_ + ": the input order must name every input channel");
    // Every element a slot reads lies in the source.
    std::int64_t last_tap = 0;
    for (int tap : layout.slot_taps) {
        require(tap >= -1, label_ + ": a slot's tap must be -1 or a tap");
        last_tap = std::max<std::int64_t>(last_tap, tap);
    }
    std::int64_t last_k = layout.depth - 1;
    for (std::uint32_t k : layout.input_order) {
        last_k = std::max<std::int64_t>(last_k, k);
    }
    const auto last =
        checked_sum({checked_product({layout.columns - 1, layout.stride_n}, "weight column offset"),
                     checked_product({last_k, layout.stride_k}, "weight input offset"),
                     checked_product({last_tap, layout.stride_j}, "weight tap offset")},
                    "last gathered weight");
    require(last < source.numel(),
            label_ + ": the layout reads past the weight " + source.describe());
    const auto slots = static_cast<std::int64_t>(layout.slot_taps.size());
    u32(slots, "weight slots");
    u32(layout.depth, "weight depth");
    u32(layout.columns, "weight columns");
    u32(layout.stride_n, "weight column stride");
    u32(layout.stride_k, "weight input stride");
    u32(layout.stride_j, "weight tap stride");
    const auto bytes = static_cast<std::size_t>(
        checked_product({slots, layout.depth, layout.columns,
                         static_cast<std::int64_t>(runtime::dtype_size(dtype))},
                        "product weight bytes"));
    matrices_ = gpu.new_buffer(bytes, runtime::Storage::gpu_only, runtime::Residency::weights,
                               label_ + " matrices");
    if (layout_.input_order.empty()) {
        layout_.input_order.resize(static_cast<std::size_t>(layout.depth));
        std::iota(layout_.input_order.begin(), layout_.input_order.end(), 0u);
    }
    transpose_only_ =
        layout_.slot_taps.size() == 1 && layout_.slot_taps.front() == 0 && layout_.stride_k == 1 &&
        layout_.stride_n != 1 &&
        std::ranges::equal(
            layout_.input_order,
            std::views::iota(0u, static_cast<std::uint32_t>(layout_.input_order.size())));
    if (bias != nullptr) {
        const std::int64_t n = layout.transposed ? layout.depth : layout.columns;
        require(bias->rank == 1 && bias->dim(0) == n,
                label_ + ": the bias must be [" + std::to_string(n) + "], not " + bias->describe());
        require(bias->is_dense() && bias->address != 0 && is_float(bias->dtype) &&
                    bias->address % runtime::dtype_size(bias->dtype) == 0,
                label_ + ": the bias must be dense, aligned BF16, F16 or F32 on the GPU, not " +
                    bias->describe());
        bias_source_ = *bias;
        bias_ =
            gpu.new_buffer(static_cast<std::size_t>(n) * sizeof(float), runtime::Storage::shared,
                           runtime::Residency::weights, label_ + " bias");
        kernels_.weights(bias->dtype, DType::f32);
    }
    kernels_.weights(source.dtype, dtype, transpose_only_);
}

void ProductWeights::rebind(const TensorView& source, const TensorView* bias,
                            std::string_view label, float scale) {
    const std::string name(label);
    require(source.is_dense() && source.address != 0 &&
                (is_float(source.dtype) || is_f8(source.dtype)) &&
                source.address % runtime::dtype_size(source.dtype) == 0,
            name + ": the weight must be dense, aligned BF16, F16, F32 or F8 on the GPU, not " +
                source.describe());
    require(!is_f8(source.dtype) || dtype_ == DType::f16, name + ": F8 weights are kept in F16");
    require(is_f8(source.dtype) || scale == 1.0f, name + ": only an F8 weight has a scale");
    require(source.same_shape(source_), name + ": the weight must have the shape of the one it " +
                                            "replaces, " + runtime::shape_text(source_) + ", not " +
                                            source.describe());
    require((bias != nullptr) == bias_.valid(),
            name + (bias_.valid() ? ": the weights have a bias, and none was given"
                                  : ": the weights have no bias, and one was given"));
    if (bias != nullptr) {
        require(bias->same_shape(bias_source_) && bias->is_dense() && bias->address != 0 &&
                    is_float(bias->dtype) && bias->address % runtime::dtype_size(bias->dtype) == 0,
                name + ": the bias must be dense, aligned BF16, F16 or F32 of the shape " +
                    runtime::shape_text(bias_source_) + " on the GPU, not " + bias->describe());
        kernels_.weights(bias->dtype, DType::f32);
    }
    kernels_.weights(source.dtype, dtype_, transpose_only_);
    source_ = source;
    if (bias != nullptr) {
        bias_source_ = *bias;
    }
    label_ = name;
    scale_ = scale;
}

WeightLayout dense_layout(const TensorView& matrix) {
    return {.depth = matrix.dim(0),
            .columns = matrix.dim(1),
            .stride_n = 1,
            .stride_k = matrix.dim(1),
            .stride_j = 0,
            .slot_taps = {0},
            .input_order = {},
            .transposed = true};
}

void ProductWeights::prepare(CommandBuffer& commands, WeightPreparation* preparation) const {
    // The bias in F32 before any product reads it: fused there by an adapter that updates it,
    // offered as its one-row matrix, otherwise copied.
    if (bias_.valid()) {
        const std::int64_t n = bias_source_.dim(0);
        const std::int64_t row[2] = {1, n};
        const TensorView source =
            TensorView::dense(bias_source_.dtype, row, bias_source_.address, bias_source_.host);
        const TensorView destination = runtime::view(bias_, DType::f32, {1, n});
        if (preparation == nullptr ||
            !preparation->prepare(label_ + ".bias", source, dense_layout(source), destination)) {
            encode_weight_copy(kernels_, commands, source, destination);
        }
    }
    if (preparation != nullptr) {
        const auto rows =
            checked_product({static_cast<std::int64_t>(layout_.slot_taps.size()), layout_.depth},
                            "prepared weight rows");
        const auto destination = runtime::view(matrices_, dtype_, {rows, layout_.columns});
        if (preparation->prepare(label_, source_, layout_, destination)) {
            return;
        }
    }
    const c1::WeightParams params{u32(layout_.depth, "depth"),
                                  u32(layout_.columns, "columns"),
                                  u32(static_cast<std::int64_t>(layout_.slot_taps.size()), "slots"),
                                  u32(layout_.stride_n, "stride"),
                                  u32(layout_.stride_k, "stride"),
                                  u32(layout_.stride_j, "stride"),
                                  scale_};
    if (transpose_only_) {
        encode_transpose(kernels_, commands, source_.dtype, source_.address, dtype_,
                         matrices_.gpu_address(), params);
        return;
    }
    commands.barrier();
    commands.bind(c1::kWeightSource, source_.address);
    commands.bind_array(c1::kWeightTaps, std::span<const int>(layout_.slot_taps));
    commands.bind_array(c1::kWeightPermutation,
                        std::span<const std::uint32_t>(layout_.input_order));
    commands.bind(c1::kWeightOutput, matrices_.gpu_address());
    commands.bind_constant(c1::kWeightParams, params);
    const std::uint32_t x = std::min<std::uint32_t>(params.columns, 64);
    commands.dispatch(kernels_.weights(source_.dtype, dtype_),
                      {groups(params.columns, x), params.depth, params.slots}, {x, 1, 1});
}

void encode_weight_copy(const ProductKernels& kernels, CommandBuffer& commands,
                        const TensorView& source, const TensorView& destination, bool transpose,
                        float scale) {
    require(is_f8(source.dtype) || scale == 1.0f, "only an F8 weight copy has a scale");
    require(source.rank == 2 && destination.rank == 2 && source.is_dense() &&
                destination.is_dense() && source.address != 0 && destination.address != 0,
            "a weight copy needs dense GPU matrices, not " + source.describe() + " and " +
                destination.describe());
    require(transpose ? source.dim(0) == destination.dim(1) && source.dim(1) == destination.dim(0)
                      : source.dim(0) == destination.dim(0) && source.dim(1) == destination.dim(1),
            "a weight copy's destination " + destination.describe() + " must have the shape of " +
                (transpose ? "the transpose of " : "") + source.describe());
    // One slot, tap 0, rows in order; the destination's rows and columns set the source strides.
    const c1::WeightParams params{u32(destination.dim(0), "copied rows"),
                                  u32(destination.dim(1), "copied columns"),
                                  1,
                                  u32(transpose ? source.dim(1) : 1, "copy stride"),
                                  u32(transpose ? 1 : source.dim(1), "copy stride"),
                                  0,
                                  scale};
    if (transpose) {
        encode_transpose(kernels, commands, source.dtype, source.address, destination.dtype,
                         destination.address, params);
        return;
    }
    std::vector<std::uint32_t> rows(params.depth);
    std::iota(rows.begin(), rows.end(), 0u);
    const std::array<int, 1> taps{0};
    commands.barrier();
    commands.bind(c1::kWeightSource, source.address);
    commands.bind_array(c1::kWeightTaps, std::span<const int>(taps));
    commands.bind_array(c1::kWeightPermutation, std::span<const std::uint32_t>(rows));
    commands.bind(c1::kWeightOutput, destination.address);
    commands.bind_constant(c1::kWeightParams, params);
    const std::uint32_t x = std::min<std::uint32_t>(params.columns, 64);
    commands.dispatch(kernels.weights(source.dtype, destination.dtype),
                      {groups(params.columns, x), params.depth, 1}, {x, 1, 1});
}

std::uint32_t ProductWeights::slot_offset(std::size_t slot) const {
    require(slot < layout_.slot_taps.size(), label_ + ": no slot " + std::to_string(slot));
    return u32(checked_product({static_cast<std::int64_t>(slot), layout_.depth, layout_.columns},
                               "weight slot offset"),
               label_ + "'s slot offset");
}

void LinearWeights::validate() const {
    require(storage != nullptr && in > 0 && out > 0 && input_blocks > 0 && in % input_blocks == 0,
            "linear weights need positive dimensions, complete blocks and prepared storage");
    require(layout == LinearLayout::kn || layout == LinearLayout::nk ||
                layout == LinearLayout::nk_blocked,
            "linear weights have an unknown layout");
    require(layout == LinearLayout::nk_blocked || input_blocks == 1,
            "only blocked linear weights may split the input");
    const bool kn = layout == LinearLayout::kn;
    require(storage->dtype() == runtime::DType::f16 && storage->depth() == (kn ? in : out) &&
                storage->columns() == (kn ? out : in / input_blocks) &&
                storage->slots() == static_cast<std::size_t>(input_blocks) &&
                storage->transposed() == !kn,
            "linear weight dimensions, dtype and layout must match their prepared storage");
    const auto bytes =
        static_cast<std::size_t>(checked_product({in, out, 2}, "linear weight bytes"));
    require(storage->bytes() >= bytes, "linear weight storage is shorter than its declared shape");
    storage->slot_offset(static_cast<std::size_t>(input_blocks - 1));
}

}  // namespace kinomtl::kernels
