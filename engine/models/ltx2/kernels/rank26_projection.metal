// Rank-26 block products for LTX's attention projections, y = x W^T + b, in three tensor-axis
// layouts of the rank-26 scheme (rank26_scheme.h: 012, 102 and 120): the forms of a chunk of
// input rows, the forms of a kn weight [K][N], and the combine that turns 26 F32 block products
// into the projection's output through its bias, gate and residual, rounded once to FP16 or F32.
// The 26 products run on KinoMTL's product family (product.metal). Each thread takes four
// consecutive columns of one row of a block. Safe math.
//
// The sums are FP32, term by term in table order from the first nonzero term, forms rounded once to
// FP16. The combine applies the bias, gate and residual in FP32 and rounds once, as KinoMTL's dense
// products and its rank-26 feed-forward (rank26.metal) do.
#include <metal_stdlib>

#include "engine/kernels/rank26_scheme.h"
#include "engine/models/ltx2/kernels/rank26_projection.h"

using namespace metal;
using namespace kinomtl::ltx2::rank26_projection;
namespace scheme = kinomtl::kernels::rank26_scheme;

constant uint kAddBias [[function_constant(kBiasConstant)]];
constant uint kAccumulate [[function_constant(kAccumulateConstant)]];

namespace {

using scheme::combine_products;
using scheme::kRank;
using scheme::left_forms;
using scheme::store_forms;

// One thread per four columns of one row of B's K x N blocks: the 26 weight forms there.
template <int K, int N>
inline void weight_forms(constant const int (*v)[K * N], const device half* source,
                         device half* forms, constant WeightParams& p, uint2 position) {
    const uint c = position.x * 4;
    const uint r = position.y;
    if (c >= p.block_columns || r >= p.block_rows) {
        return;
    }
    float4 blocks[K * N];
#pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < N; ++j) {
            blocks[i * N + j] =
                float4(*(const device half4*)(source + ulong(i * p.block_rows + r) * p.row_stride +
                                              j * p.block_columns + c));
        }
    }
    store_forms<K * N>(v, blocks, forms + ulong(r) * p.block_columns + c,
                       ulong(p.block_rows) * p.block_columns);
}

// One thread per four columns of one row of the output's M x N blocks: the output there plus the
// bias, accumulating times the gate plus the residual, rounded once to the output's type, FP16 or
// F32, the residual's too; rows past the output's are not written. The residual may be the output
// itself.
template <int M, int N, typename T>
inline void combine_out(constant const int (*w)[M * N], const device float* products,
                        device T* output, const device float* bias, const device float* gate,
                        const device T* residual, constant CombineParams& p, uint2 position) {
    using T4 = vec<T, 4>;
    const uint c = position.x * 4;
    const uint r = position.y;
    if (c >= p.block_columns || r >= p.block_rows) {
        return;
    }
    const ulong count = ulong(p.block_rows) * p.block_columns;
    const device float* at = products + ulong(r) * p.block_columns + c;
    float4 blocks[M * N];
    combine_products<M * N>(w, at, count, blocks);
#pragma clang loop unroll(full)
    for (uint i = 0; i < M; ++i) {
        const uint row = i * p.block_rows + r;
        if (row >= p.rows) {
            continue;
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < N; ++j) {
            const uint column = j * p.block_columns + c;
            float4 value = blocks[j * M + i];
            if (kAddBias != 0u) {
                value += *(const device float4*)(bias + column);
            }
            const ulong out_at = ulong(row) * p.row_stride + column;
            // Two statements, as the dense products' epilogue applies them (product.metal).
            if (kAccumulate != 0u) {
                value *= *(const device float4*)(gate + column);
                value += float4(*(const device T4*)(residual + out_at));
            }
            *(device T4*)(output + out_at) = T4(value);
        }
    }
}

}  // namespace

// Each layout's four kernels, kinomtl_r26p_{left_forms,weight_forms,combine,combine_f32}_<L>, from
// its grid M x K x N and its tables U, V and W.
#define KINOMTL_R26P_LAYOUT(L, M, K, N, U, V, W)                                                  \
    [[kernel]] void kinomtl_r26p_left_forms_##L(                                                  \
        const device half* source [[buffer(kSource)]], device half* forms [[buffer(kForms)]],     \
        constant LeftParams& p [[buffer(kParams)]], uint2 position [[thread_position_in_grid]]) { \
        left_forms<M, K>(U, source, forms, p, position);                                          \
    }                                                                                             \
    [[kernel]] void kinomtl_r26p_weight_forms_##L(const device half* source [[buffer(kSource)]],  \
                                                  device half* forms [[buffer(kForms)]],          \
                                                  constant WeightParams& p [[buffer(kParams)]],   \
                                                  uint2 position [[thread_position_in_grid]]) {   \
        weight_forms<K, N>(V, source, forms, p, position);                                        \
    }                                                                                             \
    [[kernel]] void kinomtl_r26p_combine_##L(const device float* products [[buffer(kProducts)]],  \
                                             device half* output [[buffer(kOutput)]],             \
                                             const device float* bias [[buffer(kBias)]],          \
                                             const device float* gate [[buffer(kGate)]],          \
                                             const device half* residual [[buffer(kResidual)]],   \
                                             constant CombineParams& p [[buffer(kParams)]],       \
                                             uint2 position [[thread_position_in_grid]]) {        \
        combine_out<M, N, half>(W, products, output, bias, gate, residual, p, position);          \
    }                                                                                             \
    [[kernel]] void kinomtl_r26p_combine_f32_##L(                                                 \
        const device float* products [[buffer(kProducts)]],                                       \
        device float* output [[buffer(kOutput)]], const device float* bias [[buffer(kBias)]],     \
        const device float* gate [[buffer(kGate)]],                                               \
        const device float* residual [[buffer(kResidual)]],                                       \
        constant CombineParams& p [[buffer(kParams)]],                                            \
        uint2 position [[thread_position_in_grid]]) {                                             \
        combine_out<M, N, float>(W, products, output, bias, gate, residual, p, position);         \
    }

KINOMTL_R26P_LAYOUT(012, 2, 4, 4, scheme::kU, scheme::kV, scheme::kW)
KINOMTL_R26P_LAYOUT(102, scheme::kM102, scheme::kK102, scheme::kN102, scheme::kU102.rows,
                    scheme::kV102.rows, scheme::kW102.rows)
KINOMTL_R26P_LAYOUT(120, scheme::kM120, scheme::kK120, scheme::kN120, scheme::kV, scheme::kW,
                    scheme::kU)
