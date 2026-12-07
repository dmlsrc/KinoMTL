// Sums of products over shifted windows of rows, as product.h describes, on MPP matmul2d: 32x32
// output tiles, one simdgroup each, every tap's product summed into one FP32 tile in matmul2d's
// multiply-accumulate mode, then the epilogue in FP32 and one rounding into the output type.
// Safe math, except the fast tanh inside GELU. The row count is a run-time parameter; the widths
// are too, unless the pipeline compiles them in.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include <metal_stdlib>
#include <metal_tensor>

#include "engine/kernels/epilogue.h"
#include "engine/kernels/f8.h"
#include "engine/kernels/product.h"
#include "engine/kernels/product_tile.h"

using namespace metal;
using namespace mpp::tensor_ops;
using namespace kinomtl::kernels::product;
using kinomtl::kernels::clip_finite;
using kinomtl::kernels::precise_silu;
using kinomtl::kernels::tanh_gelu;

// The runtime sets uint function constants; the flags are 0 or 1.
constant uint kAddBias [[function_constant(kBiasConstant)]];
constant uint kResidualCount [[function_constant(kResidualsConstant)]];
constant uint kApplyScale [[function_constant(kScaleConstant)]];
constant uint kApplyClip [[function_constant(kClipConstant)]];
constant uint kApplyLog [[function_constant(kLogConstant)]];
constant uint kTransposedB [[function_constant(kTransposeConstant)]];
constant uint kApplyGelu [[function_constant(kGeluConstant)]];
constant uint kApplyGate [[function_constant(kGateConstant)]];
constant uint kApplySilu [[function_constant(kSiluConstant)]];
constant uint kFixedColumns [[function_constant(kColumnsConstant)]];
constant uint kFixedDepth [[function_constant(kDepthConstant)]];
constant uint kFixedARowStride [[function_constant(kARowStrideConstant)]];
constant uint kFixedCRowStride [[function_constant(kCRowStrideConstant)]];
constant uint kPlaced [[function_constant(kPlacedConstant)]];

// The widths, as compiled in or as the parameters give them.
inline int product_columns(constant Params& p) {
    return kFixedColumns != 0u ? int(kFixedColumns) : int(p.columns);
}
inline int product_depth(constant Params& p) {
    return kFixedDepth != 0u ? int(kFixedDepth) : int(p.depth);
}
inline uint product_a_row_stride(constant Params& p) {
    return kFixedARowStride != 0u ? kFixedARowStride : p.a_row_stride;
}
inline uint product_c_row_stride(constant Params& p) {
    return kFixedCRowStride != 0u ? kFixedCRowStride : p.c_row_stride;
}

// Row stripes walked for each column stripe of a transposed product, so the tiles in flight share
// their B columns.
constant int kStripes = 8;

// The epilogue for the element at tile position (row, col): bias, GELU or SiLU, gate, residuals,
// scale, clip, log, in that order, all in FP32. gate_base is the tile's first gate row.
template <typename TC>
inline float product_epilogue(float value, int row, int col, ulong c_base, uint c_row_stride,
                              ulong gate_base, const device float* bias, const device float* gate,
                              const device TC* r1, const device TC* r2, constant Params& p) {
    if (kAddBias != 0u) {
        value += bias[col];
    }
    if (kApplyGelu != 0u) {
        value = tanh_gelu(value);
    }
    if (kApplySilu != 0u) {
        value = precise_silu(value);
    }
    if (kApplyGate != 0u) {
        value *= gate[gate_base + (ulong)row * p.gate_row_stride + (ulong)col];
    }
    const ulong index = c_base + (ulong)row * c_row_stride + (ulong)col;
    if (kResidualCount >= 1u) {
        value += float(r1[index]);
    }
    if (kResidualCount >= 2u) {
        value += float(r2[index]);
    }
    if (kApplyScale != 0u) {
        value *= p.scale;
    }
    if (kApplyClip != 0u) {
        value = clip_finite(value);
    }
    if (kApplyLog != 0u) {
        value = metal::precise::log(max(value, p.log_floor));
    }
    return value;
}

// A placed product's tile row: the element of C where its token's sub-position 0 would land
// (Placement, which lies before C for frame 0 when it drops a frame), and whether the token is
// in frame 0.
inline long placed_row_base(int u, constant Placement& pl, thread bool& first_frame) {
    const uint plane = pl.height * pl.width;
    const uint f = uint(u) / plane;
    const uint within = uint(u) - f * plane;
    const uint y = within / pl.width;
    const uint x = within - y * pl.width;
    first_frame = f == 0u;
    const long frame = long(f) * long(pl.stride_t) - long(pl.drop_frames);
    return (frame * long(pl.out_height) + long(y * pl.stride_h)) * long(pl.out_width) +
           long(x * pl.stride_w);
}

// Stores the tile's valid elements where the placement puts them, each through the epilogue and
// one rounding: staged in threadgroup memory by the cooperative layout, then each lane writes
// its own row. When the placement's channels are whole 32-column tiles, a tile is one
// sub-position of contiguous channels, and a row leaves as 32 consecutive values.
template <typename TC, typename Sum>
inline void placed_store(thread Sum& sum32, int row, int col, int tile_rows, int N, uint lane,
                         threadgroup TC* staged, device TC* c, const device float* bias,
                         const device float* gate, const device TC* r1, const device TC* r2,
                         constant Params& p, constant Placement& pl) {
    constexpr int kStagedRow = 33;
    for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
        if (sum32.is_valid_element(i)) {
            const auto index = sum32.get_multidimensional_index(i);
            const int rr = int(index[1]);
            const int cc = col + int(index[0]);
            if (rr < tile_rows && cc < N) {
                staged[rr * kStagedRow + int(index[0])] =
                    TC(product_epilogue<TC>(sum32[i], rr, cc, 0, 0, 0, bias, gate, r1, r2, p));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool first = false;
    const long base = int(lane) < tile_rows ? placed_row_base(row + int(lane), pl, first) : 0;
    if (pl.channels % 32u == 0u) {
        const uint sub = uint(col) / pl.channels;
        const uint channel = uint(col) - sub * pl.channels;
        const uint dw = sub % pl.stride_w;
        const uint dh = (sub / pl.stride_w) % pl.stride_h;
        const uint dt = sub / (pl.stride_w * pl.stride_h);
        const long offset =
            (long(dt) * long(pl.out_height) + long(dh)) * long(pl.out_width) + long(dw);
        // Each lane writes its own row, 64 contiguous bytes, in four 16-byte stores.
        if (int(lane) >= tile_rows || (first && dt < pl.drop_frames)) {
            return;
        }
        const threadgroup TC* values = staged + lane * kStagedRow;
        device TC* to = c + ulong(base + offset) * pl.channels + channel;
        if constexpr (sizeof(TC) == 2) {
            for (int j = 0; j < 32; j += 8) {
                const vec<TC, 4> lo(values[j], values[j + 1], values[j + 2], values[j + 3]);
                const vec<TC, 4> hi(values[j + 4], values[j + 5], values[j + 6], values[j + 7]);
                *(device uint4*)(to + j) = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
            }
        } else {
            for (int j = 0; j < 32; ++j) {
                to[j] = values[j];
            }
        }
        return;
    }
    if (int(lane) >= tile_rows) {
        return;
    }
    const threadgroup TC* values = staged + lane * kStagedRow;
    const int columns = min(32, N - col);
    for (int j = 0; j < columns; ++j) {
        const uint cc = uint(col + j);
        const uint sub = cc / pl.channels;
        const uint channel = cc - sub * pl.channels;
        const uint dw = sub % pl.stride_w;
        const uint dh = (sub / pl.stride_w) % pl.stride_h;
        const uint dt = sub / (pl.stride_w * pl.stride_h);
        if (first && dt < pl.drop_frames) {
            continue;
        }
        const long place =
            base + (long(dt) * long(pl.out_height) + long(dh)) * long(pl.out_width) + long(dw);
        c[ulong(place) * pl.channels + channel] = values[j];
    }
}

// One output tile at rows [row, row + 32) and columns [col, col + 32) of group g.
template <bool kTrans, typename TA, typename TB, typename TC>
inline void product_tile(const device TA* a, const device TB* b, device TC* c,
                         const device float* bias, const device float* gate, const device TC* r1,
                         const device TC* r2, const Group g, const device Tap* taps,
                         constant Params& p, constant Placement& pl, uint lane,
                         threadgroup TC* staged, int row, int col) {
    const int M = (int)p.rows;
    const int N = product_columns(p);
    const int K = product_depth(p);
    const uint a_row_stride = product_a_row_stride(p);
    const uint c_row_stride = product_c_row_stride(p);
    // One 64-bit base per tile; the tensors index within it.
    const ulong c_base = (ulong)g.c_offset + (ulong)row * c_row_stride;
    const ulong gate_base = (ulong)row * p.gate_row_stride;
    const ulong a_row = (ulong)row * a_row_stride;
    const array<int32_t, 2> a_strides{1, (int32_t)a_row_stride};
    const array<int32_t, 2> c_strides{1, (int32_t)c_row_stride};
    const dextents<int32_t, 2> b_extents =
        kTrans ? dextents<int32_t, 2>(K, N) : dextents<int32_t, 2>(N, K);

    constexpr auto desc =
        matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, kTrans, false,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    const bool interior = row + 32 <= M && col + 32 <= N;
    const int tile_rows = min(32, M - row);

    // The tile's rows of tap 0, to name the operand types; each tap rebuilds its own.
    const Tap first = taps[g.first_tap];
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> A0(
        (device TA*)a + ((long)first.a_offset + (long)a_row), dextents<int32_t, 2>(K, tile_rows),
        a_strides);
    tensor<device TB, dextents<int32_t, 2>, tensor_inline> B0((device TB*)b + first.b_offset,
                                                              b_extents);
    tensor<device TC, dextents<int32_t, 2>, tensor_inline> C0(
        c + c_base, dextents<int32_t, 2>(N, tile_rows), c_strides);
    if (interior) {
        auto tA = A0.template slice<dynamic_extent, 32>(0, 0);
        auto tB = product_b_tile<kTrans>(B0, col);
        auto tC = C0.template slice<32, 32>(col, 0);
        using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>;
        using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(tB)>;
        auto sum32 = op.template get_destination_cooperative_tensor<AT, BT, float>();
        for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
            sum32[i] = 0.0f;
        }
        op.run(tA, tB, sum32);
        for (uint t = 1u; t < g.taps; ++t) {
            const Tap tap = taps[g.first_tap + t];
            tensor<device TA, dextents<int32_t, 2>, tensor_inline> At(
                (device TA*)a + ((long)tap.a_offset + (long)a_row), dextents<int32_t, 2>(K, 32),
                a_strides);
            tensor<device TB, dextents<int32_t, 2>, tensor_inline> Bt((device TB*)b + tap.b_offset,
                                                                      b_extents);
            auto sA = At.template slice<dynamic_extent, 32>(0, 0);
            auto sB = product_b_tile<kTrans>(Bt, col);
            op.run(sA, sB, sum32);
        }
        if (kPlaced != 0u) {
            placed_store<TC>(sum32, row, col, 32, N, lane, staged, c, bias, gate, r1, r2, p, pl);
        } else if constexpr (is_same_v<TC, float>) {
            for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
                if (sum32.is_valid_element(i)) {
                    const auto index = sum32.get_multidimensional_index(i);
                    sum32[i] =
                        product_epilogue<TC>(sum32[i], int(index[1]), col + int(index[0]), c_base,
                                             c_row_stride, gate_base, bias, gate, r1, r2, p);
                }
            }
            sum32.store(tC);
        } else if constexpr (is_same_v<TA, half> && is_same_v<TB, half>) {
            auto rounded = op.template get_destination_cooperative_tensor<AT, BT, TC>();
            for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
                if (sum32.is_valid_element(i)) {
                    const auto index = sum32.get_multidimensional_index(i);
                    rounded[i] = TC(product_epilogue<TC>(sum32[i], int(index[1]),
                                                         col + int(index[0]), c_base, c_row_stride,
                                                         gate_base, bias, gate, r1, r2, p));
                }
            }
            rounded.store(tC);
        } else {
            // MPP hands out an FP16 destination tile for FP16 operands only: store each element.
            for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
                if (sum32.is_valid_element(i)) {
                    const auto index = sum32.get_multidimensional_index(i);
                    const int rr = int(index[1]);
                    const int cc = col + int(index[0]);
                    c[c_base + (ulong)rr * c_row_stride + (ulong)cc] = TC(product_epilogue<TC>(
                        sum32[i], rr, cc, c_base, c_row_stride, gate_base, bias, gate, r1, r2, p));
                }
            }
        }
    } else {
        auto eA = A0.slice(0, 0);
        auto eB = product_b_edge<kTrans>(B0, col);
        auto eC = C0.slice(col, 0);
        using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(eA)>;
        using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(eB)>;
        auto sum32 = op.template get_destination_cooperative_tensor<AT, BT, float>();
        for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
            sum32[i] = 0.0f;
        }
        op.run(eA, eB, sum32);
        for (uint t = 1u; t < g.taps; ++t) {
            const Tap tap = taps[g.first_tap + t];
            tensor<device TA, dextents<int32_t, 2>, tensor_inline> At(
                (device TA*)a + ((long)tap.a_offset + (long)a_row),
                dextents<int32_t, 2>(K, tile_rows), a_strides);
            tensor<device TB, dextents<int32_t, 2>, tensor_inline> Bt((device TB*)b + tap.b_offset,
                                                                      b_extents);
            auto sA = At.slice(0, 0);
            auto sB = product_b_edge<kTrans>(Bt, col);
            op.run(sA, sB, sum32);
        }
        // On an edge tile, is_valid_element does not bound the rows and columns of a slice with
        // dynamic extents: guard both before reading the bias, gate and residuals.
        if (kPlaced != 0u) {
            placed_store<TC>(sum32, row, col, tile_rows, N, lane, staged, c, bias, gate, r1, r2, p,
                             pl);
        } else if constexpr (is_same_v<TC, float>) {
            for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
                if (sum32.is_valid_element(i)) {
                    const auto index = sum32.get_multidimensional_index(i);
                    const int rr = int(index[1]);
                    const int cc = col + int(index[0]);
                    if (rr < tile_rows && cc < N) {
                        sum32[i] = product_epilogue<TC>(sum32[i], rr, cc, c_base, c_row_stride,
                                                        gate_base, bias, gate, r1, r2, p);
                    }
                }
            }
            sum32.store(eC);
        } else if constexpr (is_same_v<TA, half> && is_same_v<TB, half>) {
            auto rounded = op.template get_destination_cooperative_tensor<AT, BT, TC>();
            for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
                if (sum32.is_valid_element(i)) {
                    const auto index = sum32.get_multidimensional_index(i);
                    const int rr = int(index[1]);
                    const int cc = col + int(index[0]);
                    if (rr < tile_rows && cc < N) {
                        rounded[i] = TC(product_epilogue<TC>(sum32[i], rr, cc, c_base, c_row_stride,
                                                             gate_base, bias, gate, r1, r2, p));
                    }
                }
            }
            rounded.store(eC);
        } else {
            for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
                if (sum32.is_valid_element(i)) {
                    const auto index = sum32.get_multidimensional_index(i);
                    const int rr = int(index[1]);
                    const int cc = col + int(index[0]);
                    if (rr < tile_rows && cc < N) {
                        c[c_base + (ulong)rr * c_row_stride + (ulong)cc] =
                            TC(product_epilogue<TC>(sum32[i], rr, cc, c_base, c_row_stride,
                                                    gate_base, bias, gate, r1, r2, p));
                    }
                }
            }
        }
    }
}

// The tiles of one dispatch, `staged` a placed product's threadgroup tile.
template <typename TA, typename TB, typename TC>
inline void product_tiles(const device TA* a, const device TB* b, device TC* c,
                          const device float* bias, const device TC* r1, const device TC* r2,
                          const device Group* groups, const device Tap* taps, constant Params& p,
                          const device float* gate, constant Placement& pl, uint3 tg, uint lane,
                          threadgroup TC* staged) {
    const Group g = groups[tg.z];
    if (kTransposedB != 0u) {
        // Threadgroup pid takes the tiles kStripes row stripes at a time, every column stripe
        // across one band of rows before the next band.
        const int n_tiles = (product_columns(p) + 31) / 32;
        const int m_tiles = ((int)p.rows + 31) / 32;
        const int pid = int(tg.y) * n_tiles + int(tg.x);
        const int first = (pid / (kStripes * n_tiles)) * kStripes;
        const int stripes = min(m_tiles - first, kStripes);
        const int within = pid % (kStripes * n_tiles);
        product_tile<true>(a, b, c, bias, gate, r1, r2, g, taps, p, pl, lane, staged,
                           (first + within % stripes) * 32, (within / stripes) * 32);
    } else {
        product_tile<false>(a, b, c, bias, gate, r1, r2, g, taps, p, pl, lane, staged,
                            int(tg.y) * 32, int(tg.x) * 32);
    }
}

template <typename TA, typename TB, typename TC>
[[kernel]] void kinomtl_product(
    const device TA* a [[buffer(kA)]], const device TB* b [[buffer(kB)]],
    device TC* c [[buffer(kOutput)]], const device float* bias [[buffer(kBias)]],
    const device TC* r1 [[buffer(kResidual)]], const device TC* r2 [[buffer(kResidual2)]],
    const device Group* groups [[buffer(kGroups)]], const device Tap* taps [[buffer(kTaps)]],
    constant Params& p [[buffer(kParams)]], const device float* gate [[buffer(kGate)]],
    constant Placement& pl [[buffer(kPlacement)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    product_tiles<TA, TB, TC>(a, b, c, bias, r1, r2, groups, taps, p, gate, pl, tg, lane,
                              (threadgroup TC*)nullptr);
}

// A placed product (kPlacedConstant): the same tiles, each staged through threadgroup memory on
// its way to its place, in a kernel of its own so the other products keep their occupancy.
template <typename TA, typename TB, typename TC>
[[kernel]] void kinomtl_product_placed(
    const device TA* a [[buffer(kA)]], const device TB* b [[buffer(kB)]],
    device TC* c [[buffer(kOutput)]], const device float* bias [[buffer(kBias)]],
    const device TC* r1 [[buffer(kResidual)]], const device TC* r2 [[buffer(kResidual2)]],
    const device Group* groups [[buffer(kGroups)]], const device Tap* taps [[buffer(kTaps)]],
    constant Params& p [[buffer(kParams)]], const device float* gate [[buffer(kGate)]],
    constant Placement& pl [[buffer(kPlacement)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup TC staged[32 * 33];
    product_tiles<TA, TB, TC>(a, b, c, bias, r1, r2, groups, taps, p, gate, pl, tg, lane, staged);
}

// Operand and output types, A_B_C. The FP32 vocoder runs f32_f32_f32; its FP16 form, the audio
// decoder's 1x1 convolutions and the transformer's linears run FP16 operands into FP32 or FP16
// outputs; mixed operands feed an FP16 decoder output into FP32 weights.
template [[host_name("kinomtl_product_f32_f32_f32")]] [[kernel]]
decltype(kinomtl_product<float, float, float>) kinomtl_product<float, float, float>;
template [[host_name("kinomtl_product_f16_f16_f32")]] [[kernel]]
decltype(kinomtl_product<half, half, float>) kinomtl_product<half, half, float>;
template [[host_name("kinomtl_product_f16_f16_f16")]] [[kernel]]
decltype(kinomtl_product<half, half, half>) kinomtl_product<half, half, half>;
template [[host_name("kinomtl_product_f32_f16_f32")]] [[kernel]]
decltype(kinomtl_product<float, half, float>) kinomtl_product<float, half, float>;
template [[host_name("kinomtl_product_f16_f32_f32")]] [[kernel]]
decltype(kinomtl_product<half, float, float>) kinomtl_product<half, float, float>;
template [[host_name("kinomtl_product_f32_f16_f16")]] [[kernel]]
decltype(kinomtl_product<float, half, half>) kinomtl_product<float, half, half>;
// Placed products: the diffusion video decoder's pixel shuffles and unpatchify, FP16 throughout.
template [[host_name("kinomtl_product_placed_f16_f16_f16")]] [[kernel]]
decltype(kinomtl_product_placed<half, half, half>) kinomtl_product_placed<half, half, half>;

// A weight's source value in FP32: a floating value as it is, an F8 byte as its F16 weight
// (scaled_f16).
inline float weight_value(bfloat value, float) { return float(value); }
inline float weight_value(half value, float) { return float(value); }
inline float weight_value(float value, float) { return value; }
inline float weight_value(f8_e4m3 value, float scale) { return scaled_f16(value, scale); }
inline float weight_value(f8_e5m2 value, float scale) { return scaled_f16(value, scale); }

// Rearranges a weight into the B layout: slot s's matrix holds source tap taps[s] (or zeros for
// -1), with row k from input channel permutation[k]. One thread per output element, N fastest.
template <typename TS, typename TD>
[[kernel]] void kinomtl_product_weights(const device TS* source [[buffer(kWeightSource)]],
                                        const device int* taps [[buffer(kWeightTaps)]],
                                        const device uint* permutation
                                        [[buffer(kWeightPermutation)]],
                                        device TD* out [[buffer(kWeightOutput)]],
                                        constant WeightParams& p [[buffer(kWeightParams)]],
                                        uint3 gid [[thread_position_in_grid]]) {
    const uint n = gid.x;
    const uint k = gid.y;
    const uint s = gid.z;
    if (n >= p.columns || k >= p.depth || s >= p.slots) {
        return;
    }
    const int tap = taps[s];
    float value = 0.0f;
    if (tap >= 0) {
        value = weight_value(source[(ulong)n * p.stride_n + (ulong)permutation[k] * p.stride_k +
                                    (ulong)tap * p.stride_j],
                             p.scale);
    }
    out[((ulong)s * p.depth + k) * p.columns + n] = TD(value);
}

template [[host_name("kinomtl_product_weights_bf16_f32")]] [[kernel]]
decltype(kinomtl_product_weights<bfloat, float>) kinomtl_product_weights<bfloat, float>;
template [[host_name("kinomtl_product_weights_bf16_f16")]] [[kernel]]
decltype(kinomtl_product_weights<bfloat, half>) kinomtl_product_weights<bfloat, half>;
template [[host_name("kinomtl_product_weights_f16_f16")]] [[kernel]]
decltype(kinomtl_product_weights<half, half>) kinomtl_product_weights<half, half>;
template [[host_name("kinomtl_product_weights_f16_f32")]] [[kernel]]
decltype(kinomtl_product_weights<half, float>) kinomtl_product_weights<half, float>;
template [[host_name("kinomtl_product_weights_f32_f32")]] [[kernel]]
decltype(kinomtl_product_weights<float, float>) kinomtl_product_weights<float, float>;
template [[host_name("kinomtl_product_weights_f32_f16")]] [[kernel]]
decltype(kinomtl_product_weights<float, half>) kinomtl_product_weights<float, half>;
template [[host_name("kinomtl_product_weights_f8_e4m3_f16")]] [[kernel]]
decltype(kinomtl_product_weights<f8_e4m3, half>) kinomtl_product_weights<f8_e4m3, half>;
template [[host_name("kinomtl_product_weights_f8_e5m2_f16")]] [[kernel]]
decltype(kinomtl_product_weights<f8_e5m2, half>) kinomtl_product_weights<f8_e5m2, half>;
template [[host_name("kinomtl_product_weights_f8_e4m3_f32")]] [[kernel]]
decltype(kinomtl_product_weights<f8_e4m3, float>) kinomtl_product_weights<f8_e4m3, float>;
template [[host_name("kinomtl_product_weights_f8_e5m2_f32")]] [[kernel]]
decltype(kinomtl_product_weights<f8_e5m2, float>) kinomtl_product_weights<f8_e5m2, float>;

// The same rearrangement when it is a transpose alone, of a [N][K] weight whose rows are K
// contiguous inputs into [K][N]: one slot, tap 0, rows in order. Element (k, n) is source element
// n * stride_n + k. Each 32 x 8 threadgroup moves a 32 x 32 tile through threadgroup memory: it
// reads 32 source rows of 32 consecutive inputs and writes 32 destination rows of 32 consecutive
// outputs, where the gather, one thread per output, reads its source 2 stride_n bytes apart
// across a simdgroup. The values are the gather's: the source element as a float, rounded once.
template <typename TS, typename TD>
[[kernel]] void kinomtl_product_weights_transposed(
    const device TS* source [[buffer(kWeightSource)]], device TD* out [[buffer(kWeightOutput)]],
    constant WeightParams& p [[buffer(kWeightParams)]], uint2 tile [[threadgroup_position_in_grid]],
    uint2 at [[thread_position_in_threadgroup]]) {
    threadgroup float staged[32][33];  // [n][k], padded so a column's reads take every bank
    const uint k0 = tile.x * 32;
    const uint n0 = tile.y * 32;
    for (uint row = at.y; row < 32; row += 8) {
        const uint n = n0 + row;
        const uint k = k0 + at.x;
        if (n < p.columns && k < p.depth) {
            staged[row][at.x] = weight_value(source[(ulong)n * p.stride_n + k], p.scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = at.y; row < 32; row += 8) {
        const uint k = k0 + row;
        const uint n = n0 + at.x;
        if (n < p.columns && k < p.depth) {
            out[(ulong)k * p.columns + n] = TD(staged[at.x][row]);
        }
    }
}

template [[host_name("kinomtl_product_weights_transposed_bf16_f32")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<bfloat, float>)
    kinomtl_product_weights_transposed<bfloat, float>;
template [[host_name("kinomtl_product_weights_transposed_bf16_f16")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<bfloat, half>)
    kinomtl_product_weights_transposed<bfloat, half>;
template [[host_name("kinomtl_product_weights_transposed_f16_f16")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<half, half>)
    kinomtl_product_weights_transposed<half, half>;
template [[host_name("kinomtl_product_weights_transposed_f16_f32")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<half, float>)
    kinomtl_product_weights_transposed<half, float>;
template [[host_name("kinomtl_product_weights_transposed_f32_f32")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<float, float>)
    kinomtl_product_weights_transposed<float, float>;
template [[host_name("kinomtl_product_weights_transposed_f32_f16")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<float, half>)
    kinomtl_product_weights_transposed<float, half>;
template [[host_name("kinomtl_product_weights_transposed_f8_e4m3_f16")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<f8_e4m3, half>)
    kinomtl_product_weights_transposed<f8_e4m3, half>;
template [[host_name("kinomtl_product_weights_transposed_f8_e5m2_f16")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<f8_e5m2, half>)
    kinomtl_product_weights_transposed<f8_e5m2, half>;
template [[host_name("kinomtl_product_weights_transposed_f8_e4m3_f32")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<f8_e4m3, float>)
    kinomtl_product_weights_transposed<f8_e4m3, float>;
template [[host_name("kinomtl_product_weights_transposed_f8_e5m2_f32")]] [[kernel]]
decltype(kinomtl_product_weights_transposed<f8_e5m2, float>)
    kinomtl_product_weights_transposed<f8_e5m2, float>;
