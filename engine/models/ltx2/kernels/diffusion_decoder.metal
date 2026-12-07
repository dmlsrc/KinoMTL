// The LTX diffusion video decoder's passes:
//
//   ltx_qk_norm_rope     an attention's queries and keys from its input rows: the Q and K
//                        products with their biases, the per-head RMSNorm, the query scale and the
//                        3-D rotary embedding, the norm and rotation in the products' epilogue, so
//                        the raw projections are never written
//   ltx_context_sharpen  an unsharp mask of each frame of the final stage's context, the blur a
//                        separable Gaussian
//
// Safe math.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include <metal_stdlib>
#include <metal_tensor>

#include "engine/kernels/product_tile.h"
#include "engine/models/ltx2/kernels/diffusion_decoder.h"

using namespace metal;
using namespace mpp::tensor_ops;
using namespace kinomtl::ltx2::diffusion_decoder;
using kinomtl::kernels::product::product_b_edge;
using kinomtl::kernels::product::product_b_tile;

constant uint kTransposed [[function_constant(kQkTransposedConstant)]];
constant uint kRadius [[function_constant(kSharpenRadiusConstant)]];
constant uint kFixedWidth [[function_constant(kQkWidthConstant)]];
constant uint kFixedInputStride [[function_constant(kQkInputStrideConstant)]];
constant uint kFixedOutputStride [[function_constant(kQkOutputStrideConstant)]];

// The widths, as compiled in or as the parameters give them.
inline uint qk_width(constant QkParams& p) { return kFixedWidth != 0u ? kFixedWidth : p.width; }
inline uint qk_input_stride(constant QkParams& p) {
    return kFixedInputStride != 0u ? kFixedInputStride : p.input_row_stride;
}
inline uint qk_output_stride(constant QkParams& p, bool is_key) {
    return kFixedOutputStride != 0u ? kFixedOutputStride
                                    : (is_key ? p.key_row_stride : p.query_row_stride);
}

// The epilogue of one SIMD group's 32x32 product: 32 tokens by half a head's 64 channels, the
// other half in SIMD group `group ^ 1`, which shares the row sums through `sums`.
//
// Each value is the FP32 sum plus its bias, rounded to FP16. The head's RMSNorm sums the
// rounded values' squares in FP32 and multiplies each by rsqrt(mean + eps) and then by its
// channel's norm weight in FP32, rounding once; a query is then scaled by 1/8 in FP16. The
// rotation of each adjacent channel pair (e, o) by its angle a is (e cos a - o sin a,
// e sin a + o cos a) in FP32 from the tables, rounded to FP16.
//
// MPP's 32x32 destination gives slot i of lane l column c0 + 8 ((i % 8) / 2) + i % 2 of row
// r0 + 8 (i / 8), with c0 = 2 (l & 1) + 4 ((l >> 3) & 1) and r0 from bits 1, 2 and 4 of l. So
// slots 2k and 2k + 1 hold one rotary pair, slots 8j to 8j + 7 one row, and a row's 32 columns lie
// in lanes l, l ^ 1, l ^ 8 and l ^ 9. The core suite's tests hold the pass to that layout.
template <typename Sum, typename Rounded, typename Destination>
inline void qk_epilogue(thread Sum& sum, thread Rounded& xt, thread Destination& destination,
                        const device float* bias, const device half* norm,
                        const device float2* rotary, constant QkParams& p, threadgroup float* sums,
                        uint row, uint group, uint lane, bool is_key, int half_col, int bias_col) {
    float squares[4];
    uint tile_rows[4];
    for (uint j = 0u; j < 4u; ++j) {
        float folded = 0.0f;
        for (uint m = 0u; m < 8u; ++m) {
            const uint16_t i = uint16_t(8u * j + m);
            const half value =
                half(sum[i] + bias[bias_col + int(sum.get_multidimensional_index(i)[0])]);
            xt[i] = value;
            folded = fma(float(value), float(value), folded);
        }
        folded += simd_shuffle_xor(folded, ushort(1));
        folded += simd_shuffle_xor(folded, ushort(8));
        squares[j] = folded;
        tile_rows[j] = uint(sum.get_multidimensional_index(uint16_t(8u * j))[1]);
    }
    if ((lane & 9u) == 0u) {
        for (uint j = 0u; j < 4u; ++j) {
            sums[group * 32u + tile_rows[j]] = squares[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each row's inverse RMS over the whole head, both halves summed in one order, and its
    // token's place in the grid. A row past the last token, in an edge tile, reads the last
    // token's tables and is never stored.
    const uint first = group & ~1u;
    const uint plane = p.grid_height * p.grid_width;
    float inverse[4];
    uint t[4], h[4], w[4];
    for (uint j = 0u; j < 4u; ++j) {
        const float total =
            sums[first * 32u + tile_rows[j]] + sums[(first + 1u) * 32u + tile_rows[j]];
        inverse[j] = precise::rsqrt(total / float(kHeadDim) + p.eps);
        const uint token = min(row + tile_rows[j], p.rows - 1u);
        t[j] = token / plane;
        const uint within = token - t[j] * plane;
        h[j] = within / p.grid_width;
        w[j] = within - h[j] * p.grid_width;
    }
    for (uint k = 0u; k < 16u; ++k) {
        const uint16_t i = uint16_t(2u * k);
        const uint j = k / 4u;
        const uint c = uint(half_col) + uint(sum.get_multidimensional_index(i)[0]);
        half y0 = half(float(xt[i]) * inverse[j] * float(norm[c]));
        half y1 = half(float(xt[i + 1]) * inverse[j] * float(norm[c + 1u]));
        if (!is_key) {
            y0 = y0 * 0.125h;
            y1 = y1 * 0.125h;
        }
        float2 angle;
        if (c < kRotaryFrames) {
            angle = rotary[t[j] * (kRotaryFrames / 2u) + c / 2u];
        } else if (c < kRotaryFrames + kRotaryRows) {
            angle = rotary[p.rotary_rows + h[j] * (kRotaryRows / 2u) + (c - kRotaryFrames) / 2u];
        } else {
            angle = rotary[p.rotary_columns + w[j] * (kRotaryColumns / 2u) +
                           (c - kRotaryFrames - kRotaryRows) / 2u];
        }
        const float even = float(y0);
        const float odd = float(y1);
        xt[i] = half(even * angle.x - odd * angle.y);
        xt[i + 1] = half(even * angle.y + odd * angle.x);
    }
    xt.store(destination);
}

// Runs one SIMD group's product of the A rows and the B columns into an FP32 tile, then its
// epilogue into the destination.
template <typename Op, typename ATile, typename BTile, typename Destination>
inline void qk_product(thread Op& op, thread ATile& a, thread BTile& b,
                       thread Destination& destination, const device float* bias,
                       const device half* norm, const device float2* rotary, constant QkParams& p,
                       threadgroup float* sums, uint row, uint group, uint lane, bool is_key,
                       int half_col, int bias_col) {
    using AT = __tensor_ops_detail::__remove_addrspace_t<ATile>;
    using BT = __tensor_ops_detail::__remove_addrspace_t<BTile>;
    auto sum = op.template get_destination_cooperative_tensor<AT, BT, float>();
    for (uint16_t i = 0; i < sum.get_capacity(); ++i) {
        sum[i] = 0.0f;
    }
    op.run(a, b, sum);
    auto xt = op.template get_destination_cooperative_tensor<AT, BT, half>();
    qk_epilogue(sum, xt, destination, bias, norm, rotary, p, sums, row, group, lane, is_key,
                half_col, bias_col);
}

template <bool kTrans>
inline void qk_tile(const device half* x, const device half* weight, const device float* bias,
                    const device half* query_norm, const device half* key_norm,
                    const device float2* rotary, device half* query, device half* key,
                    constant QkParams& p, threadgroup float* sums, uint head, uint row, uint group,
                    uint lane) {
    const bool is_key = group >= 2u;
    const int half_col = int(group & 1u) * 32;
    const int out_col = int(head) * int(kHeadDim) + half_col;
    const int K = int(qk_width(p));
    const int N = 2 * K;
    const int bias_col = (is_key ? K : 0) + out_col;
    const int tile_rows = min(32, int(p.rows - row));
    const uint in_stride = qk_input_stride(p);
    const uint out_stride = qk_output_stride(p, is_key);
    // One 64-bit base for the tile's rows; the tensors index within them.
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(
        (device half*)x + ulong(row) * in_stride, dextents<int32_t, 2>(K, tile_rows),
        array<int32_t, 2>{1, int32_t(in_stride)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(
        (device half*)weight, kTrans ? dextents<int32_t, 2>(K, N) : dextents<int32_t, 2>(N, K));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> C(
        (is_key ? key : query) + ulong(row) * out_stride, dextents<int32_t, 2>(K, tile_rows),
        array<int32_t, 2>{1, int32_t(out_stride)});
    constexpr auto desc =
        matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, kTrans, false,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    const device half* norm = is_key ? key_norm : query_norm;
    if (tile_rows == 32) {
        auto a = A.template slice<dynamic_extent, 32>(0, 0);
        auto b = product_b_tile<kTrans>(B, bias_col);
        auto c = C.template slice<32, 32>(out_col, 0);
        qk_product(op, a, b, c, bias, norm, rotary, p, sums, row, group, lane, is_key, half_col,
                   bias_col);
    } else {
        auto a = A.slice(0, 0);
        auto b = product_b_edge<kTrans>(B, bias_col);
        auto c = C.slice(out_col, 0);
        qk_product(op, a, b, c, bias, norm, rotary, p, sums, row, group, lane, is_key, half_col,
                   bias_col);
    }
}

// Threadgroup (head, tile) takes the 32 tokens from tile * 32 and one head, four SIMD groups:
// group 0 the query's first 32 channels, 1 its last 32, 2 and 3 the key's. Heads of one tile run
// in consecutive threadgroups, which read the same input rows.
[[kernel]] void ltx_qk_norm_rope(
    const device half* x [[buffer(kQkInput)]], const device half* weight [[buffer(kQkWeight)]],
    const device float* bias [[buffer(kQkBias)]],
    const device half* query_norm [[buffer(kQkQueryNorm)]],
    const device half* key_norm [[buffer(kQkKeyNorm)]],
    const device float2* rotary [[buffer(kQkRotary)]], device half* query [[buffer(kQkQuery)]],
    device half* key [[buffer(kQkKey)]], constant QkParams& p [[buffer(kQkParams)]],
    uint2 tg [[threadgroup_position_in_grid]], uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[4 * 32];
    if (kTransposed != 0u) {
        qk_tile<true>(x, weight, bias, query_norm, key_norm, rotary, query, key, p, sums, tg.x,
                      tg.y * 32u, group, lane);
    } else {
        qk_tile<false>(x, weight, bias, query_norm, key_norm, rotary, query, key, p, sums, tg.x,
                       tg.y * 32u, group, lane);
    }
}

// The sum of row y's taps about column x, as an FP32 fma chain from the leftmost tap, y and the
// columns clamped to the frame.
inline float4 sharpen_row(const device half4* frame, int y, uint x, uint row_quads,
                          constant SharpenParams& p) {
    const device half4* source = frame + ulong(clamp(y, 0, int(p.height) - 1)) * row_quads;
    float4 sum = float4(0.0f);
    for (int dx = -int(kRadius); dx <= int(kRadius); ++dx) {
        const uint column = uint(clamp(int(x) + dx, 0, int(p.width) - 1));
        sum = fma(float4(source[column * p.quads]), float4(p.taps[dx + int(kRadius)]), sum);
    }
    return sum;
}

// out = c + amount (c - blur(c)) for a channels-last context [frames][height][width][channels],
// blur(c) the Gaussian of c's frame and channel over rows and columns, the taps reaching kRadius
// cells each way and indices clamped to the frame: blur = sum over dy of taps[dy] row(y + dy),
// row(y) = sum over dx of taps[dx] c(y, x + dx), each sum an FP32 fma chain from dy, dx = -kRadius
// up, and the result rounded once to FP16.
//
// Thread (quad, segment, frame) takes four adjacent channels of one column, quad = x * quads +
// channel / 4, and walks the segment's rows down, keeping the last 2 kRadius + 1 row sums: each
// output reads its row's 2 kRadius + 1 neighbors once, where the full neighborhood takes
// (2 kRadius + 1)^2, and its row sums are the ones the neighborhood's would be, bit for bit.
// Offsets are 64-bit; the walk is bounded by the segment.
[[kernel]] void ltx_context_sharpen(const device half4* input [[buffer(kSharpenInput)]],
                                    device half4* output [[buffer(kSharpenOutput)]],
                                    constant SharpenParams& p [[buffer(kSharpenParams)]],
                                    uint3 gid [[thread_position_in_grid]]) {
    const uint row_quads = p.width * p.quads;
    if (gid.x >= row_quads) {
        return;
    }
    const uint x = gid.x / p.quads;
    const uint quad = gid.x - x * p.quads;
    const uint first = gid.y * p.segment_rows;
    const uint last = min(first + p.segment_rows, p.height);
    if (first >= last) {
        return;
    }
    const device half4* frame = input + ulong(gid.z) * p.height * row_quads + quad;
    device half4* out = output + ulong(gid.z) * p.height * row_quads + gid.x;
    float4 rows[2 * kMaxSharpenRadius + 1];
    for (uint k = 0u; k < 2u * kRadius; ++k) {
        rows[k] = sharpen_row(frame, int(first) - int(kRadius) + int(k), x, row_quads, p);
    }
    for (uint y = first; y < last; ++y) {
        rows[2u * kRadius] = sharpen_row(frame, int(y) + int(kRadius), x, row_quads, p);
        float4 blurred = float4(0.0f);
        for (uint k = 0u; k <= 2u * kRadius; ++k) {
            blurred = fma(rows[k], float4(p.taps[k]), blurred);
        }
        for (uint k = 0u; k < 2u * kRadius; ++k) {
            rows[k] = rows[k + 1u];
        }
        const ulong at = ulong(y) * row_quads;
        const float4 center = float4(frame[at + ulong(x) * p.quads]);
        out[at] = half4(center + p.amount * (center - blurred));
    }
}
