// AlphaTensor's rank-26 scheme for 2x4x4 block products (rank26_scheme.h): the forms of a product's
// left operand, rows of activations, and of its weight, and the combines that turn 26 F32 block
// products into a feed-forward's results: one applies tanh GELU and writes the next product's
// left forms, the other writes FP16 rows through a gate and a residual. The 26 products run on
// the product family (product.metal). Each thread takes four consecutive columns of one row of a
// block. Safe math, except the fast tanh inside GELU, as in product.metal.
//
// The forms and combines sum in FP32, term by term in table order from the first nonzero term,
// forms rounded once to FP16. The combines also apply the bias, GELU, gate and residual in FP32 and
// round once, as KinoMTL's dense products do in their epilogue (product.metal).
#include <metal_stdlib>

#include "engine/kernels/epilogue.h"
#include "engine/kernels/rank26_scheme.h"
#include "engine/models/ltx2/kernels/rank26.h"

using namespace metal;
using namespace kinomtl::kernels::rank26_scheme;
using namespace kinomtl::ltx2::rank26;
using kinomtl::kernels::tanh_gelu;

constant uint kAddBias [[function_constant(kBiasConstant)]];
constant uint kApplyGate [[function_constant(kGateConstant)]];
constant uint kAddResidual [[function_constant(kResidualConstant)]];

// One thread per four columns of one row of A's blocks: the 26 left forms there.
[[kernel]] void kinomtl_rank26_left_forms(const device half* source [[buffer(kSource)]],
                                          device half* forms [[buffer(kForms)]],
                                          constant LeftFormsParams& p [[buffer(kParams)]],
                                          uint2 position [[thread_position_in_grid]]) {
    left_forms<2, 4>(kU, source, forms, p, position);
}

// One thread per four K elements of one row n of B's blocks: the 26 weight forms there.
[[kernel]] void kinomtl_rank26_weight_forms(const device half* source [[buffer(kSource)]],
                                            device half* forms [[buffer(kForms)]],
                                            constant WeightFormsParams& p [[buffer(kParams)]],
                                            uint2 position [[thread_position_in_grid]]) {
    const uint k = position.x * 4;
    const uint n = position.y;
    if (k >= p.block_rows || n >= p.block_columns) {
        return;
    }
    float4 blocks[kRightBlocks];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            blocks[i * 4 + j] = float4(
                *(const device half4*)(source + ulong(j * p.block_columns + n) * p.row_stride +
                                       ulong(i) * p.block_stride + k));
        }
    }
    store_forms<kRightBlocks>(kV, blocks, forms + ulong(n) * p.block_rows + k,
                              ulong(p.block_columns) * p.block_rows);
}

// One thread per four columns of one row of the output's blocks: the output there plus the bias,
// through tanh GELU and rounded to FP16, rows past the output's zero, then their 26 left forms,
// the next product's, whose 2 x 4 blocks the output's are.
[[kernel]] void kinomtl_rank26_combine_gelu_forms(const device float* products
                                                  [[buffer(kProducts)]],
                                                  device half* forms [[buffer(kForms)]],
                                                  const device float* bias [[buffer(kBias)]],
                                                  constant CombineParams& p [[buffer(kParams)]],
                                                  uint2 position [[thread_position_in_grid]]) {
    const uint c = position.x * 4;
    const uint r = position.y;
    if (c >= p.block_columns || r >= p.block_rows) {
        return;
    }
    const ulong count = ulong(p.block_rows) * p.block_columns;
    const ulong at = ulong(r) * p.block_columns + c;
    float4 blocks[kOutputBlocks];
    combine_products<kOutputBlocks>(kW, products + at, count, blocks);
    float4 hidden[kLeftBlocks];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        const uint row = i * p.block_rows + r;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            float4 value = blocks[j * 2 + i];
            if (kAddBias != 0u) {
                value += *(const device float4*)(bias + j * p.block_columns + c);
            }
            hidden[i * 4 + j] = row < p.rows ? float4(half4(tanh_gelu(value))) : float4(0.0f);
        }
    }
    store_forms<kLeftBlocks>(kU, hidden, forms + at, count);
}

// One thread per four columns of one row of the output's blocks: the output there plus the bias,
// times the gate, plus the residual, rounded once to the output's type, FP16 or, for the
// transformer's F32 hidden states, F32, the residual's too; rows past the output's are not
// written. The residual may be the output itself.
template <typename T>
[[kernel]] void kinomtl_rank26_combine_out(const device float* products [[buffer(kProducts)]],
                                           device T* output [[buffer(kOutput)]],
                                           const device float* bias [[buffer(kBias)]],
                                           const device float* gate [[buffer(kGate)]],
                                           const device T* residual [[buffer(kResidual)]],
                                           constant CombineParams& p [[buffer(kParams)]],
                                           uint2 position [[thread_position_in_grid]]) {
    using T4 = vec<T, 4>;
    const uint c = position.x * 4;
    const uint r = position.y;
    if (c >= p.block_columns || r >= p.block_rows) {
        return;
    }
    const ulong count = ulong(p.block_rows) * p.block_columns;
    float4 blocks[kOutputBlocks];
    combine_products<kOutputBlocks>(kW, products + ulong(r) * p.block_columns + c, count, blocks);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        const uint row = i * p.block_rows + r;
        if (row >= p.rows) {
            continue;
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            const uint column = j * p.block_columns + c;
            float4 value = blocks[j * 2 + i];
            if (kAddBias != 0u) {
                value += *(const device float4*)(bias + column);
            }
            if (kApplyGate != 0u) {
                value *= *(const device float4*)(gate + ulong(row) * p.gate_row_stride + column);
            }
            const ulong at = ulong(row) * p.row_stride + column;
            if (kAddResidual != 0u) {
                value += float4(*(const device T4*)(residual + at));
            }
            *(device T4*)(output + at) = T4(value);
        }
    }
}

template [[host_name("kinomtl_rank26_combine_out")]] [[kernel]]
decltype(kinomtl_rank26_combine_out<half>) kinomtl_rank26_combine_out<half>;
template [[host_name("kinomtl_rank26_combine_out_f32")]] [[kernel]]
decltype(kinomtl_rank26_combine_out<float>) kinomtl_rank26_combine_out<float>;
