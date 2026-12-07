#include "engine/models/ltx2/kernels/rank26.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/rank26_scheme.h"
#include "engine/kernels/rank26_scheme.hpp"
#include "engine/models/ltx2/kernels/rank26.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::LinearLayout;
using kernels::LinearWeights;
using kernels::ProductKernels;
using kernels::u32;
using runtime::Signal;
namespace r26 = rank26;
namespace scheme = kernels::rank26_scheme;
using runtime::DType;

constexpr std::uint32_t kThreads = r26::kThreadgroup;

constexpr Require require("rank-26 feed-forward: ");

runtime::Buffer scratch(runtime::Gpu& gpu, std::int64_t elements, std::int64_t element_bytes,
                        const char* label) {
    const auto bytes = kernels::checked_product({elements, element_bytes}, label);
    return gpu.new_buffer(static_cast<std::size_t>(bytes), runtime::Storage::gpu_only,
                          runtime::Residency::activations, label);
}

}  // namespace

Rank26FeedForward::Rank26FeedForward(runtime::Gpu& gpu, const ProductKernels& kernels,
                                     std::int64_t dim, std::int64_t inner, std::int64_t chunk_rows,
                                     DType output)
    : kernels_(kernels), dim_(dim), inner_(inner), chunk_rows_(chunk_rows), output_(output) {
    require(output == DType::f16 || output == DType::f32,
            "the output is F16 or F32, not " + std::string(runtime::dtype_name(output)));
    require(supports(dim, inner), "widths must be positive multiples of 128, not " +
                                      std::to_string(dim) + " and " + std::to_string(inner));
    require(chunk_rows > 0 && chunk_rows % 2 == 0,
            "a chunk must be a positive even number of rows, not " + std::to_string(chunk_rows));
    const std::int64_t half = chunk_rows / 2;
    const std::int64_t rank = scheme::kRank;
    const auto weights = kernels::checked_product({rank, inner / 4, dim / 4}, "rank-26 weights");
    const auto left = kernels::checked_product({rank, half, dim / 4}, "rank-26 left forms");
    const auto hidden = kernels::checked_product({rank, half, inner / 4}, "rank-26 hidden forms");
    // Establish MPP form offsets before allocation. Shader-wide offsets use 64 bits.
    (void)u32(kernels::checked_product({rank - 1, inner / 4, dim / 4}, "rank-26 weight offset"),
              "rank-26 weight offset");
    (void)kernels::i32(kernels::checked_product({rank - 1, half, dim / 4}, "rank-26 left offset"),
                       "rank-26 left offset");
    (void)kernels::i32(
        kernels::checked_product({rank - 1, half, inner / 4}, "rank-26 hidden offset"),
        "rank-26 hidden offset");
    // The forms' and combines' pipelines, built at once.
    std::array<std::array<runtime::FunctionConstant, 1>, 2> gelu_constants{};
    std::array<std::array<runtime::FunctionConstant, 3>, 8> out_constants{};
    std::vector<runtime::PipelineRequest> requests = {
        {&left_forms_, "kinomtl_rank26_left_forms"},
        {&weight_forms_, "kinomtl_rank26_weight_forms"}};
    const char* out_function =
        output == DType::f32 ? "kinomtl_rank26_combine_out_f32" : "kinomtl_rank26_combine_out";
    for (const std::uint32_t bias : {0u, 1u}) {
        gelu_constants[bias] = {{{r26::kBiasConstant, bias}}};
        requests.push_back(
            {&gelu_forms_[bias], "kinomtl_rank26_combine_gelu_forms", gelu_constants[bias]});
        for (const std::uint32_t gate : {0u, 1u}) {
            for (const std::uint32_t residual : {0u, 1u}) {
                std::array<runtime::FunctionConstant, 3>& constants =
                    out_constants[bias * 4 + gate * 2 + residual];
                constants = {{{r26::kBiasConstant, bias},
                              {r26::kGateConstant, gate},
                              {r26::kResidualConstant, residual}}};
                requests.push_back({&out_[bias][gate][residual], out_function, constants});
            }
        }
    }
    gpu.library("ltx2_rank26").build(requests);
    up_forms_ = scratch(gpu, weights, 2, "rank-26 up weight forms");
    down_forms_ = scratch(gpu, weights, 2, "rank-26 down weight forms");
    left_ = scratch(gpu, left, 2, "rank-26 left forms");
    up_products_ = scratch(gpu, hidden, 4, "rank-26 up products");
    hidden_ = scratch(gpu, hidden, 2, "rank-26 hidden forms");
    down_products_ = scratch(gpu, left, 4, "rank-26 down products");
}

void Rank26FeedForward::build_for() const { build_for(kernels_, dim_, inner_); }

void Rank26FeedForward::build_for(const ProductKernels& kernels, std::int64_t dim,
                                  std::int64_t inner) {
    // encode()'s up products, dim to inner blocks, then its down products, from transposed forms.
    (void)kernels::rank26_products_pipeline(kernels, dim / 4, inner / 4, true);
    (void)kernels::rank26_products_pipeline(kernels, inner / 4, dim / 4, true);
}

std::size_t Rank26FeedForward::scratch_bytes() const noexcept {
    return up_forms_.size() + down_forms_.size() + left_.size() + up_products_.size() +
           hidden_.size() + down_products_.size();
}

void Rank26FeedForward::encode_weight_forms(runtime::CommandBuffer& commands, std::uint64_t source,
                                            std::uint64_t forms, std::int64_t block_rows,
                                            std::int64_t block_columns, std::int64_t block_stride,
                                            std::int64_t row_stride) const {
    const r26::WeightFormsParams params{
        u32(block_rows, "a weight block's rows"), u32(block_columns, "a weight block's columns"),
        u32(block_stride, "the weight's block stride"), u32(row_stride, "the weight's row stride")};
    commands.barrier();
    commands.bind(r26::kSource, source);
    commands.bind(r26::kForms, forms);
    commands.bind_constant(r26::kParams, params);
    commands.dispatch(
        weight_forms_,
        kernels::rank26_groups(block_rows / 4, block_columns, kThreads, "weight forms"),
        {kThreads, 1, 1});
}

void Rank26FeedForward::encode(runtime::CommandBuffer& commands, const LinearWeights& up,
                               const LinearWeights& down, const Signal& input, const Signal& output,
                               std::uint64_t gate, const Signal* residual) const {
    up.validate();
    down.validate();
    require(up.in == dim_ && up.out == inner_ && up.layout == LinearLayout::nk,
            std::string(up.label) + " must be a " + std::to_string(dim_) + " to " +
                std::to_string(inner_) + " layer in the nk layout");
    require(down.in == inner_ && down.out == dim_ && down.layout == LinearLayout::nk_blocked &&
                down.input_blocks == 4,
            std::string(down.label) + " must be a " + std::to_string(inner_) + " to " +
                std::to_string(dim_) + " layer in nk_blocked over four input blocks");
    const std::int64_t rows = input.length;
    require(rows >= 0 && input.dtype == DType::f16 && input.channels == dim_ &&
                input.address % 8 == 0 && (rows == 0 || input.address != 0),
            "the input must be 8-byte aligned F16 [rows, " + std::to_string(dim_) + "], not " +
                input.describe());
    const std::uint64_t alignment = output_ == DType::f32 ? 16 : 8;
    const std::string type = output_ == DType::f32 ? "F32" : "F16";
    require(output.dtype == output_ && output.channels == dim_ && output.length == rows &&
                output.address % alignment == 0 && output.address != input.address &&
                (rows == 0 || output.address != 0),
            "the output must be " + std::to_string(alignment) + "-byte aligned " + type + " [" +
                std::to_string(rows) + ", " + std::to_string(dim_) +
                "], apart from the input, not " + output.describe());
    require(
        residual == nullptr ||
            (residual->dtype == output_ && residual->channels == dim_ && residual->length == rows &&
             residual->address % alignment == 0 && (rows == 0 || residual->address != 0)),
        "a residual must be laid out as the output");
    require(gate % 16 == 0, "the gate must be a 16-byte aligned GPU address");
    if (rows == 0) {
        return;
    }
    kernels::checked_product({rows, dim_, 2}, "rank-26 input bytes");
    kernels::checked_product({rows, dim_, static_cast<std::int64_t>(runtime::dtype_size(output_))},
                             "rank-26 output bytes");
    // Down's input blocks are its rank-26 K blocks: matrix i holds B's block row i.
    const std::int64_t first_block = down.block_offset(0);
    const std::int64_t down_block = std::int64_t{down.block_offset(1)} - first_block;
    for (std::size_t i = 2; i < 4; ++i) {
        require(std::int64_t{down.block_offset(i)} ==
                    first_block + static_cast<std::int64_t>(i) * down_block,
                std::string(down.label) + "'s input blocks are not evenly spaced");
    }
    const std::int64_t dim_block = dim_ / 4, inner_block = inner_ / 4;
    encode_weight_forms(commands, up.address() + std::uint64_t{up.block_offset(0)} * 2,
                        up_forms_.gpu_address(), dim_block, inner_block, dim_block, dim_);
    encode_weight_forms(commands, down.address() + static_cast<std::uint64_t>(first_block) * 2,
                        down_forms_.gpu_address(), inner_block, dim_block, down_block, inner_block);
    const std::uint64_t up_bias = up.bias(), down_bias = down.bias();
    const runtime::Pipeline& gelu_forms = gelu_forms_[up_bias != 0 ? 1 : 0];
    const runtime::Pipeline& combine_out =
        out_[down_bias != 0 ? 1 : 0][gate != 0 ? 1 : 0][residual != nullptr ? 1 : 0];
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(dim_) * 2;
    const std::uint64_t output_row_bytes =
        static_cast<std::uint64_t>(dim_) * runtime::dtype_size(output_);
    for (std::int64_t start = 0; start < rows; start += chunk_rows_) {
        const std::int64_t count = std::min(chunk_rows_, rows - start);
        const std::int64_t half = (count + 1) / 2;
        const std::uint64_t offset = static_cast<std::uint64_t>(start) * row_bytes;
        const std::uint64_t output_offset = static_cast<std::uint64_t>(start) * output_row_bytes;

        const r26::LeftFormsParams left{u32(count, "a chunk's rows"), u32(half, "half a chunk"),
                                        u32(dim_block, "a block's columns"),
                                        u32(dim_, "the input's row stride")};
        commands.barrier();
        commands.bind(r26::kSource, input.address + offset);
        commands.bind(r26::kForms, left_.gpu_address());
        commands.bind_constant(r26::kParams, left);
        commands.dispatch(left_forms_,
                          kernels::rank26_groups(dim_block / 4, half, kThreads, "left forms"),
                          {kThreads, 1, 1});

        kernels::encode_rank26_products(kernels_, commands, left_.gpu_address(),
                                        up_forms_.gpu_address(), up_products_.gpu_address(), half,
                                        dim_block, inner_block, true);

        const r26::CombineParams hidden{u32(count, "a chunk's rows"), u32(half, "half a chunk"),
                                        u32(inner_block, "a block's columns"), 0, 0};
        commands.barrier();
        commands.bind(r26::kProducts, up_products_.gpu_address());
        commands.bind(r26::kForms, hidden_.gpu_address());
        commands.bind(r26::kBias, up_bias != 0 ? up_bias : up_products_.gpu_address());
        commands.bind_constant(r26::kParams, hidden);
        commands.dispatch(
            gelu_forms, kernels::rank26_groups(inner_block / 4, half, kThreads, "the GELU combine"),
            {kThreads, 1, 1});

        kernels::encode_rank26_products(kernels_, commands, hidden_.gpu_address(),
                                        down_forms_.gpu_address(), down_products_.gpu_address(),
                                        half, inner_block, dim_block, true);

        const r26::CombineParams out{u32(count, "a chunk's rows"), u32(half, "half a chunk"),
                                     u32(dim_block, "a block's columns"),
                                     u32(dim_, "the output's row stride"), 0};
        const std::uint64_t written = output.address + output_offset;
        commands.barrier();
        commands.bind(r26::kProducts, down_products_.gpu_address());
        commands.bind(r26::kOutput, written);
        // Unused slots still need an address the kernel never reads; the output's will do.
        commands.bind(r26::kBias, down_bias != 0 ? down_bias : written);
        commands.bind(r26::kGate, gate != 0 ? gate : written);
        commands.bind(r26::kResidual,
                      residual != nullptr ? residual->address + output_offset : written);
        commands.bind_constant(r26::kParams, out);
        commands.dispatch(
            combine_out,
            kernels::rank26_groups(dim_block / 4, half, kThreads, "the output combine"),
            {kThreads, 1, 1});
    }
}

}  // namespace kinomtl::ltx2
