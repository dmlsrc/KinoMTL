// Kernels over plain arrays of values (values.metal), which keep small conversions and checks of
// GPU data on the GPU: a zero fill, a scan for the first value that is not finite, rows of a
// matrix copied, gathered or converted through one operation, such as the small weights a model
// prepares and the activations it moves, and a SwiGLU's SiLU times up.
//
// Every encode function puts a barrier before each of its dispatches, so a sequence of them runs
// in order and each sees the writes of the ones before.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// The family's ten pipelines, built at once when it is made, so no encode builds one.
class ValueKernels {
   public:
    explicit ValueKernels(runtime::Gpu& gpu);

    const runtime::Pipeline& fill_zero() const noexcept { return fill_zero_; }
    // Throws kinomtl::Error for a type the family lacks: scans read F16 or F32, maps read BF16,
    // F16 or F32 and write F16 or F32.
    const runtime::Pipeline& first_nonfinite(runtime::DType values) const;
    const runtime::Pipeline& map(runtime::DType source, runtime::DType destination) const;
    const runtime::Pipeline& silu_mul() const;

   private:
    runtime::Pipeline fill_zero_;
    std::array<runtime::Pipeline, 2> first_nonfinite_;      // [F32 values]
    std::array<std::array<runtime::Pipeline, 2>, 3> maps_;  // [BF16, F16, F32][F32 out]
    runtime::Pipeline silu_mul_;
};

// Zeros `words` 32-bit words from `address`, a 4-byte aligned GPU address.
void encode_fill_zero(const ValueKernels& kernels, runtime::CommandBuffer& commands,
                      std::uint64_t address, std::int64_t words);

// What a map does to each value, in FP32, before its one rounding.
struct ValueMap {
    enum class Operation { copy, add, exp_add };
    Operation operation = Operation::copy;
    float addend = 0.0f;  // added by add, and by exp_add after the exp
};

// Converts `source` into `destination`, both dense with GPU addresses aligned to their types and
// seen as matrices of rows of their last dimension: each value through `map` in FP32, then
// rounded to the destination's type to nearest, ties to even. Without `rows`, the two have one
// shape and row k reads row k; with it, one entry for each destination row, row k reads source
// row rows[k], and the rows have one width. Throws kinomtl::Error, before encoding anything, for
// views or a table that do not fit.
void encode_map(const ValueKernels& kernels, runtime::CommandBuffer& commands,
                const runtime::TensorView& source, const runtime::TensorView& destination,
                const ValueMap& map = {}, std::span<const std::uint32_t> rows = {});

// SiLU times up of a gate/up product: output [rows, hidden] from `gate_up` [rows, 2 * hidden],
// both dense F16 with 8-byte aligned GPU addresses, value n of row r silu(g) * u for g =
// gate_up[r][n] and u = gate_up[r][hidden + n], with silu(g) = g / (1 + exp(-g)) in FP32 with the
// precise exp, rounded to FP16, and the product rounded to FP16. hidden is a multiple of 4. Throws
// kinomtl::Error, before encoding anything, for views that do not fit.
void encode_silu_mul(const ValueKernels& kernels, runtime::CommandBuffer& commands,
                     const runtime::TensorView& gate_up, const runtime::TensorView& output);

// Where the GPU records the first value of a tensor that is not finite: a word for each of
// `slots` scans, in shared memory, read once the scan's commands have completed.
class FiniteCheck {
   public:
    FiniteCheck(runtime::Gpu& gpu, const ValueKernels& kernels, int slots = 1);

    // Encodes slot `slot` cleared, then a scan of `values`, dense F16 or F32 with a GPU address,
    // fewer than 2^32 of them. Throws kinomtl::Error, before encoding anything, for other values.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& values,
                int slot = 0) const;
    // The index of the first value the scan found not finite, or nothing when all are finite.
    std::optional<std::int64_t> first(int slot = 0) const;

   private:
    const ValueKernels& kernels_;
    int slots_;
    runtime::Buffer verdicts_;  // U32 [slots]
};

}  // namespace kinomtl::kernels
