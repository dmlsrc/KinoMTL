#include "engine/kernels/adapter_fusion.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "engine/kernels/adapter_fusion.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {
namespace {
namespace p = adapter_fusion;
constexpr Require require("adapter kernel: ");
static_assert(sizeof(p::Term) == 32 && alignof(p::Term) == 8);

unsigned int type(runtime::DType dtype) {
    switch (dtype) {
        case runtime::DType::f32:
            return 0;
        case runtime::DType::f16:
            return 1;
        case runtime::DType::bf16:
            return 2;
        default:
            throw Error("adapter kernel: a floating-point tensor is required");
    }
}

// A base's type: a floating one's, or 3 and 4 for F8 E4M3 and E5M2, read with the base's scale.
unsigned int base_type(runtime::DType dtype) {
    switch (dtype) {
        case runtime::DType::f8_e4m3:
            return 3;
        case runtime::DType::f8_e5m2:
            return 4;
        default:
            return type(dtype);
    }
}

void matrix(const runtime::TensorView& view, bool f8 = false) {
    require(view.rank == 2 && view.dim(0) > 0 && view.dim(1) > 0 && view.is_dense() &&
                view.address != 0 && view.address % runtime::dtype_size(view.dtype) == 0 &&
                view.numel() <= std::numeric_limits<std::uint32_t>::max(),
            "a nonempty aligned dense matrix within 32-bit indexing is required");
    (void)(f8 ? base_type(view.dtype) : type(view.dtype));
}
// Each term as the kernel reads it.
std::vector<p::Term> descriptors_of(std::span<const LowRankTerm> terms) {
    std::vector<p::Term> descriptors;
    for (const auto& term : terms) {
        descriptors.push_back({term.down.address, term.up.address,
                               static_cast<unsigned int>(term.down.dim(0)), type(term.down.dtype),
                               type(term.up.dtype), term.scale});
    }
    return descriptors;
}
}  // namespace

AdapterFusion::AdapterFusion(runtime::Gpu& gpu) : library_(gpu.library("adapter_fusion")) {}

bool AdapterFusion::supports(std::span<const LowRankTerm> terms) noexcept {
    if (terms.size() > p::kMaximumTerms) return false;
    if (terms.empty()) return true;
    const LowRankTerm* main = &terms.front();
    for (const auto& term : terms) {
        if (term.down.shape[0] > p::kMaximumRank) return false;
        if (term.down.shape[0] > main->down.shape[0]) main = &term;
    }
    const auto same = [](const runtime::TensorView& a, const runtime::TensorView& b) {
        return a.address == b.address && a.dtype == b.dtype && a.same_shape(b);
    };
    for (const auto& term : terms) {
        if (term.down.shape[0] > 64 && !(same(term.down, main->down) && same(term.up, main->up)))
            return false;
    }
    return true;
}

void AdapterFusion::encode(runtime::CommandBuffer& commands, const runtime::TensorView& base,
                           std::span<const LowRankTerm> terms, const runtime::TensorView& output,
                           bool transposed, std::uint64_t failure,
                           AdapterOutputLayout output_layout, float base_scale) const {
    matrix(base, true);
    require(base_type(base.dtype) >= 3 || base_scale == 1.0f, "only an F8 base has a scale");
    matrix(output);
    require(base.numel() == output.numel() && base.address != output.address,
            "the output must be a separate matrix with the base's element count");
    require(output.dtype != runtime::DType::bf16, "output must be F16 or F32");
    require(supports(terms), "single-pass profile bound exceeded");
    require(failure % alignof(std::uint32_t) == 0, "the failure word must be aligned");
    const auto rows = static_cast<unsigned int>(base.dim(0));
    const auto columns = static_cast<unsigned int>(base.dim(1));
    require(output_layout.input_blocks != 0 && columns % output_layout.input_blocks == 0,
            "output input blocks must divide the base's column count");
    require(!output_layout.transposed || output_layout.input_blocks == 1,
            "a transposed output cannot also split input blocks");
    require(!transposed || (!output_layout.transposed && output_layout.input_blocks == 1),
            "a custom output layout requires a base stored as [out, in]");
    const auto output_rows =
        output_layout.transposed ? base.dim(1) : base.dim(0) * output_layout.input_blocks;
    const auto output_columns =
        output_layout.transposed ? base.dim(0) : base.dim(1) / output_layout.input_blocks;
    require(output.dim(0) == output_rows && output.dim(1) == output_columns,
            "the output shape does not match its physical layout");
    for (const auto& term : terms) {
        matrix(term.down);
        matrix(term.up);
        require(term.down.dim(0) == term.up.dim(1) &&
                    term.down.dim(1) == (transposed ? rows : columns) &&
                    term.up.dim(0) == (transposed ? columns : rows) && std::isfinite(term.scale),
                "factor shapes and scale must match the base");
    }
    std::vector<p::Term> descriptors = descriptors_of(terms);
    const runtime::Pipeline& pipeline =
        fusion_pipeline(base, terms, output, transposed, failure != 0, output_layout);
    if (descriptors.empty()) descriptors.emplace_back();
    commands.barrier();
    commands.bind_array(p::kTerms, std::span<const p::Term>(descriptors));
    commands.bind(p::kBase, base.address);
    commands.bind_constant(p::kBaseScale, base_scale);
    commands.bind(p::kOutput, output.address);
    // The unchecked specialization never touches this argument, but the runtime binds no nulls.
    commands.bind(p::kFailure, failure != 0 ? failure : output.address);
    commands.dispatch(pipeline, {(columns - 1) / 32 + 1, (rows - 1) / 64 + 1, 1}, {128, 1, 1});
}

const runtime::Pipeline& AdapterFusion::fusion_pipeline(const runtime::TensorView& base,
                                                        std::span<const LowRankTerm> terms,
                                                        const runtime::TensorView& output,
                                                        bool transposed, bool check,
                                                        AdapterOutputLayout output_layout) const {
    const auto rows = static_cast<unsigned int>(base.dim(0));
    const auto columns = static_cast<unsigned int>(base.dim(1));
    const auto destination_layout = output_layout.transposed         ? 1u
                                    : output_layout.input_blocks > 1 ? 2u
                                                                     : 0u;
    const std::vector<p::Term> factors = descriptors_of(terms);
    unsigned int down_types = 0, up_types = 0;
    unsigned int main_term = 0;
    for (std::size_t i = 0; i < factors.size(); ++i) {
        down_types |= factors[i].down_type << (i * 2);
        up_types |= factors[i].up_type << (i * 2);
        if (factors[i].rank > factors[main_term].rank) main_term = static_cast<unsigned int>(i);
    }
    unsigned int main_copies = 0;
    for (std::size_t i = 0; i < factors.size(); ++i) {
        const auto& candidate = factors[i];
        const auto& main = factors[main_term];
        if (candidate.down == main.down && candidate.up == main.up && candidate.rank == main.rank &&
            candidate.down_type == main.down_type && candidate.up_type == main.up_type)
            main_copies |= 1u << i;
    }
    std::vector constants{
        runtime::FunctionConstant{p::kBaseType, base_type(base.dtype)},
        runtime::FunctionConstant{p::kOutputType, type(output.dtype)},
        runtime::FunctionConstant{p::kTransposed, transposed ? 1u : 0u},
        runtime::FunctionConstant{p::kTermCount, static_cast<unsigned int>(terms.size())},
        runtime::FunctionConstant{p::kCheck, check ? 1u : 0u},
        runtime::FunctionConstant{p::kRows, rows},
        runtime::FunctionConstant{p::kColumns, columns},
        runtime::FunctionConstant{p::kDownTypes, down_types},
        runtime::FunctionConstant{p::kUpTypes, up_types},
        runtime::FunctionConstant{p::kMainTerm, main_term},
        runtime::FunctionConstant{p::kMainCopies, main_copies},
        runtime::FunctionConstant{p::kDestinationLayout, destination_layout},
        runtime::FunctionConstant{p::kDestinationBlocks, output_layout.input_blocks},
    };
    for (unsigned int i = 0; i < p::kMaximumTerms; ++i) {
        constants.push_back({p::kRank0 + i, i < factors.size() ? factors[i].rank : 0});
    }
    std::string key = "fusion";
    for (const auto& constant : constants) key += " " + std::to_string(constant.value);
    return pipelines_.get(
        key, [&] { return library_.pipeline("kinomtl_adapter_fusion", constants, 128); });
}

void AdapterFusion::build_for(const runtime::TensorView& base, std::span<const LowRankTerm> terms,
                              const runtime::TensorView& output, bool transposed, bool check,
                              AdapterOutputLayout output_layout) const {
    (void)fusion_pipeline(base, terms, output, transposed, check, output_layout);
}

void AdapterFusion::encode_check(runtime::CommandBuffer& commands, const runtime::TensorView& value,
                                 std::uint64_t failure) const {
    matrix(value);
    require(failure != 0 && failure % alignof(std::uint32_t) == 0,
            "an aligned failure word is required");
    const std::array constants{runtime::FunctionConstant{p::kOutputType, type(value.dtype)}};
    const runtime::Pipeline& pipeline =
        pipelines_.get("check " + std::to_string(type(value.dtype)),
                       [&] { return library_.pipeline("kinomtl_adapter_check", constants, 256); });
    commands.barrier();
    commands.bind(p::kOutput, value.address);
    commands.bind(p::kFailure, failure);
    commands.bind_constant(p::kParams, p::Params{static_cast<unsigned int>(value.numel()), 1});
    const auto count = static_cast<std::uint32_t>(value.numel());
    commands.dispatch(pipeline, {(count - 1) / 4096 + 1, 1, 1}, {256, 1, 1});
}
}  // namespace kinomtl::kernels
