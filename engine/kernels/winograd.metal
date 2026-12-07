// Banded F(6x6, 3x3) Winograd convolutions, 3x3x3 or with one temporal tap 3x3, causal along height
// or not, their input's PixelNorm and SiLU, and a 3x3x3 weight's temporal taps summed for a
// convolution of one frame.
//
// - The filter transform reads PyTorch's OITHW weights straight from the checkpoint (BF16) in a
//   stored channel order the host chooses.
// - The input transform repeats the first and last frames itself, and reads either a whole
//   activation or the rows of one band that PixelNorm and SiLU wrote into scratch just before it.
// - The output transform writes each band into the full destination, adds an optional residual,
//   and can store channels as depth-to-space, unpatchify or space-to-depth places them, or keep
//   only one phase of rows and columns, a strided convolution's outputs.
// - The filter transform can sum a 3x3x3 weight's temporal taps into one 3x3 filter, for the
//   encoder's one frame, which every temporal window holds three times.
// - The audio decoder's 3x3 convolutions run with one temporal tap and no temporal padding, and
//   a causal one reads two rows above each tile instead of one on each side.
//
// Safe math, except SiLU's exp and division (pixel_norm_silu). Extents are run-time
// parameters.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include <metal_stdlib>
#include <metal_tensor>

#include "engine/kernels/winograd.h"

using namespace metal;
using namespace mpp::tensor_ops;
using namespace kinomtl::kernels::winograd;

constant uint kResidualFlag [[function_constant(kResidualConstant)]];
constant uint kTaps [[function_constant(kTapsConstant)]];

// v = B^T d, factored: 8 spatial values in, 8 transformed out.
#define WG_IN8(d0, d1, d2, d3, d4, d5, d6, d7, v)            \
    {                                                        \
        float _t1 = (d2) + (d6) - (d4) * 4.25f;              \
        float _t2 = (d1) + (d5) - (d3) * 4.25f;              \
        float _t3 = (d6) + (d2) * 0.25f - (d4) * 1.25f;      \
        float _t4 = (d1) * 0.5f - (d3) * 2.5f + (d5) * 2.0f; \
        float _t5 = (d6) + ((d2) - (d4) * 1.25f) * 4.0f;     \
        float _t6 = (d1) * 2.0f - (d3) * 2.5f + (d5) * 0.5f; \
        v[0] = (d0) - (d6) + ((d4) - (d2)) * 5.25f;          \
        v[1] = _t1 + _t2;                                    \
        v[2] = _t1 - _t2;                                    \
        v[3] = _t3 + _t4;                                    \
        v[4] = _t3 - _t4;                                    \
        v[5] = _t5 + _t6;                                    \
        v[6] = _t5 - _t6;                                    \
        v[7] = (d7) - (d1) + ((d3) - (d5)) * 5.25f;          \
    }

// y = A^T Y, factored: 8 transformed values in, 6 spatial out.
#define WG_OUT8(y0, y1, y2, y3, y4, y5, y6, y7, o)        \
    {                                                     \
        float _e0 = (y1) + (y2);                          \
        float _e1 = (y1) - (y2);                          \
        float _e2 = (y3) + (y4);                          \
        float _e3 = (y3) - (y4);                          \
        float _e4 = (y5) + (y6);                          \
        float _e5 = (y5) - (y6);                          \
        o[0] = (y0) + _e0 + _e2 + _e4;                    \
        o[1] = _e1 + _e3 * 2.0f + _e5 * 0.5f;             \
        o[2] = _e0 + _e2 * 4.0f + _e4 * 0.25f;            \
        o[3] = _e1 + _e3 * 8.0f + _e5 * 0.125f;           \
        o[4] = _e0 + _e2 * 16.0f + _e4 * 0.0625f;         \
        o[5] = _e1 + _e3 * 32.0f + _e5 * 0.03125f + (y7); \
    }

inline float wg_dot3(float a0, float b0, float a1, float b1, float a2, float b2) {
    return fma(a2, b2, fma(a1, b1, fma(a0, b0, 0.0f)));
}

// G, the filter transform's 8x3 matrix.
constant float kG[8][3] = {
    {1.0f, 0.0f, 0.0f},
    {-2.0f / 9.0f, -2.0f / 9.0f, -2.0f / 9.0f},
    {-2.0f / 9.0f, 2.0f / 9.0f, -2.0f / 9.0f},
    {1.0f / 90.0f, 1.0f / 45.0f, 2.0f / 45.0f},
    {1.0f / 90.0f, -1.0f / 45.0f, 2.0f / 45.0f},
    {32.0f / 45.0f, 16.0f / 45.0f, 8.0f / 45.0f},
    {32.0f / 45.0f, -16.0f / 45.0f, 8.0f / 45.0f},
    {0.0f, 0.0f, 1.0f},
};

// PixelNorm and SiLU into a tensor of their own, for a convolution that reads it plainly: the
// squares summed in FP32 (FP16 squares overflow on real latents) and a precise root, then SiLU with
// fast exp and division, whose error is far below the FP16 rounding of the Winograd transform the
// values feed. The source pixels are a run of rows of every frame (PixelNormSiluParams), the rows
// one Winograd band reads; the grid's second axis is the run, so no thread divides (64-bit
// division, which a run index computed from a flat pixel index needs, is emulated, and made this
// kernel several times slower on 128 channels). One simdgroup per pixel; channels must be a
// multiple of 4. The input is FP16, or FP32 for the encoder's residual stream past FP16's range,
// whose normalized values FP16 holds.
template <typename T>
[[kernel]] void pixel_norm_silu(const device T* input [[buffer(kPixelNormSiluInput)]],
                                device half* output [[buffer(kPixelNormSiluOutput)]],
                                constant PixelNormSiluParams& p [[buffer(kPixelNormSiluParams)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]],
                                uint simd_groups [[simdgroups_per_threadgroup]],
                                uint2 group [[threadgroup_position_in_grid]]) {
    const uint offset = group.x * simd_groups + simd_group;
    if (offset >= p.band_pixels) {
        return;
    }
    // One 64-bit base per run, 32-bit offsets within it: 64-bit integer arithmetic is emulated.
    const device T* run_in = input + ((ulong)group.y * p.frame_pixels + p.first_pixel) * p.channels;
    device half* run_out = output + (ulong)group.y * p.band_pixels * p.channels;
    const device vec<T, 4>* row = (const device vec<T, 4>*)(run_in + offset * p.channels);
    device half4* out = (device half4*)(run_out + offset * p.channels);
    const uint vectors = p.channels / 4u;
    float sum = 0.0f;
    for (uint index = lane; index < vectors; index += 32u) {
        const float4 value = float4(row[index]);
        sum += dot(value, value);
    }
    const float scale = metal::precise::rsqrt(simd_sum(sum) / float(p.channels) + p.eps);
    for (uint index = lane; index < vectors; index += 32u) {
        const float4 value = float4(row[index]) * scale;
        out[index] = half4(metal::fast::divide(value, 1.0f + metal::fast::exp(-value)));
    }
}

template [[host_name("pixel_norm_silu")]] [[kernel]]
decltype(pixel_norm_silu<half>) pixel_norm_silu<half>;
template [[host_name("pixel_norm_silu_f32")]] [[kernel]]
decltype(pixel_norm_silu<float>) pixel_norm_silu<float>;

// Transforms one slab of output channels' filters: u = G g G^T for each input channel and
// temporal tap. One thread per (stored output channel, input channel, tap).
template <typename T>
[[kernel]] void winograd_filter_transform(const device T* weight [[buffer(kFilterWeight)]],
                                          const device uint* permutation
                                          [[buffer(kFilterPermutation)]],
                                          device half* taps [[buffer(kFilterOutput)]],
                                          constant FilterParams& p [[buffer(kFilterParams)]],
                                          uint3 gid [[thread_position_in_grid]]) {
    const uint n = gid.x;
    const uint cin = gid.y;
    const uint tap = gid.z;
    if (n >= p.slab_channels || cin >= p.in_channels || tap >= p.taps) {
        return;
    }
    const uint source = permutation[p.slab_start + n];
    const device T* g =
        weight + ((ulong)source * p.in_channels + cin) * (9ul * p.weight_taps) + tap * 9u;
    // A weight with more taps than transformed sums them, in FP32 (FilterParams::weight_taps).
    float k[3][3];
    for (uint i = 0u; i < 3u; ++i) {
        for (uint j = 0u; j < 3u; ++j) {
            float sum = 0.0f;
            for (uint t = 0u; t < p.weight_taps / p.taps; ++t) {
                sum += float(g[t * 9u + i * 3u + j]);
            }
            k[i][j] = sum;
        }
    }
    float x[8][3];
    for (uint r = 0u; r < 8u; ++r) {
        for (uint j = 0u; j < 3u; ++j) {
            x[r][j] = wg_dot3(kG[r][0], k[0][j], kG[r][1], k[1][j], kG[r][2], k[2][j]);
        }
    }
    const ulong plane = (ulong)p.in_channels * p.slab_channels;
    device half* out = taps + (ulong)tap * 64ul * plane + (ulong)cin * p.slab_channels + n;
    for (uint r = 0u; r < 8u; ++r) {
        for (uint s = 0u; s < 8u; ++s) {
            const float u = wg_dot3(x[r][0], kG[s][0], x[r][1], kG[s][1], x[r][2], kG[s][2]);
            out[(ulong)(r * 8u + s) * plane] = half(u);
        }
    }
}

template [[host_name("winograd_filter_transform_bf16")]] [[kernel]]
decltype(winograd_filter_transform<bfloat>) winograd_filter_transform<bfloat>;
template [[host_name("winograd_filter_transform_f16")]] [[kernel]]
decltype(winograd_filter_transform<half>) winograd_filter_transform<half>;
// F32 weights: filters the host derives, such as an upsampler's phases, whose summed taps BF16
// cannot hold.
template [[host_name("winograd_filter_transform_f32")]] [[kernel]]
decltype(winograd_filter_transform<float>) winograd_filter_transform<float>;

// Transforms one band of 8x8 input tiles for every padded frame: padded frame q reads input frame
// clamp(q - time_pad, 0, F - 1), or zeros outside the frames with zero_time_edges, and spatial
// edges read zeros. One thread per (channel, tile).
template <typename TO>
[[kernel]] void winograd_input_transform(const device half* inp [[buffer(kInputSource)]],
                                         device TO* out [[buffer(kInputTransformed)]],
                                         constant InputParams& p [[buffer(kInputParams)]],
                                         uint3 thread_position_in_grid [[thread_position_in_grid]],
                                         uint3 threadgroup_position_in_grid
                                         [[threadgroup_position_in_grid]]) {
    const uint c = thread_position_in_grid.x;
    if (c >= p.channels) {
        return;
    }
    const uint tw = threadgroup_position_in_grid.y;
    const uint z = threadgroup_position_in_grid.z;
    const uint padded = z / p.band_rows;
    const uint th = z - padded * p.band_rows;
    const int unclamped = (int)padded - (int)p.time_pad;
    const uint frame = (uint)clamp(unclamped, 0, (int)p.frames - 1);
    const bool zeros = p.zero_time_edges != 0u && (unclamped < 0 || unclamped >= (int)p.frames);

    const int row0 = (int)((th + p.band_start) * 6u) - (int)p.pad_top;
    const int col0 = (int)(tw * 6u) - 1;
    const int first_row = (int)p.source_row0;
    // One 64-bit base, at this thread's frame and channel, and 32-bit offsets within the frame:
    // 64-bit integer arithmetic is emulated. The host checks that a frame and a band's planes
    // stay below 2^32 elements.
    const device half* src = inp + (ulong)frame * p.source_rows * p.width * p.channels + c;

    float d[8][8];
    for (uint i = 0u; i < 8u; ++i) {
        const int r = row0 + (int)i;
        // Every row in the frame that the band reads is in the source.
        const bool rok = !zeros && (r >= 0) && (r < (int)p.height);
        const uint rpixel = (uint)(max(r, first_row) - first_row) * p.width;
        for (uint j = 0u; j < 8u; ++j) {
            const int q = col0 + (int)j;
            float value = 0.0f;
            if (rok && q >= 0 && q < (int)p.width) {
                value = (float)src[(rpixel + (uint)q) * p.channels];
            }
            d[i][j] = value;
        }
    }

    float v[8];
    float z1[8][8];
    for (uint j = 0u; j < 8u; ++j) {
        WG_IN8(d[0][j], d[1][j], d[2][j], d[3][j], d[4][j], d[5][j], d[6][j], d[7][j], v);
        for (uint q = 0u; q < 8u; ++q) {
            z1[q][j] = v[q];
        }
    }

    // z = padded * band_rows + th, so this is the tile's index among the band's padded tiles.
    const uint tile = z * p.tile_cols + tw;
    const uint plane = p.padded_frames * p.band_rows * p.tile_cols * p.channels;
    device TO* dst = out + tile * p.channels + c;
    for (uint q = 0u; q < 8u; ++q) {
        WG_IN8(z1[q][0], z1[q][1], z1[q][2], z1[q][3], z1[q][4], z1[q][5], z1[q][6], z1[q][7], v);
        for (uint s = 0u; s < 8u; ++s) {
            dst[(q * 8u + s) * plane] = TO(v[s]);
        }
    }
}

// FP16 transformed inputs, or FP32 for a layer whose output needs the precision.
template [[host_name("winograd_input_transform_f16")]] [[kernel]]
decltype(winograd_input_transform<half>) winograd_input_transform<half>;
template [[host_name("winograd_input_transform_f32")]] [[kernel]]
decltype(winograd_input_transform<float>) winograd_input_transform<float>;

// One transform plane's temporal taps summed in an FP32 tile. Tap k reads the transformed input k
// frames on, so with three taps kept frame f sums padded frames f, f + 1 and f + 2 against taps
// 0, 1 and 2; with one, the plane's product alone. 32x32 output tiles, one simdgroup each, in
// matmul2d's multiply-accumulate mode.
template <typename TA>
[[kernel]] void winograd_tap_sum(const device TA* a [[buffer(kTapSumTransformed)]],
                                 const device half* filters [[buffer(kTapSumFilters)]],
                                 device float* c [[buffer(kTapSumProduct)]],
                                 constant TapSumParams& p [[buffer(kTapSumParams)]],
                                 uint3 tg [[threadgroup_position_in_grid]]) {
    const int M = (int)p.rows;
    const int N = (int)p.columns;
    const int K = (int)p.depth;
    device TA* a_ptr = (device TA*)a + (ulong)tg.z * p.padded_rows * (ulong)K;
    const ulong shift = (ulong)p.shift * (ulong)K;
    const ulong plane = (ulong)tg.z * (ulong)K * (ulong)N;
    const ulong tap = 64ul * (ulong)K * (ulong)N;
    device half* b_ptr = (device half*)filters + plane;
    device float* c_ptr = c + (ulong)tg.z * (ulong)M * (ulong)N;
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> A0(a_ptr, dextents<int32_t, 2>(K, M));
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> A1(a_ptr + shift,
                                                              dextents<int32_t, 2>(K, M));
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> A2(a_ptr + 2ul * shift,
                                                              dextents<int32_t, 2>(K, M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B0(b_ptr, dextents<int32_t, 2>(N, K));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B1(b_ptr + tap,
                                                                dextents<int32_t, 2>(N, K));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B2(b_ptr + 2ul * tap,
                                                                dextents<int32_t, 2>(N, K));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(c_ptr, dextents<int32_t, 2>(N, M));
    constexpr auto desc =
        matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, false, false,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    const int row = int(tg.y) * 32;
    const int col = int(tg.x) * 32;
    if (row + 32 <= M && col + 32 <= N) {
        auto tA0 = A0.template slice<dynamic_extent, 32>(0, row);
        auto tA1 = A1.template slice<dynamic_extent, 32>(0, row);
        auto tA2 = A2.template slice<dynamic_extent, 32>(0, row);
        auto tB0 = B0.template slice<32, dynamic_extent>(col, 0);
        auto tB1 = B1.template slice<32, dynamic_extent>(col, 0);
        auto tB2 = B2.template slice<32, dynamic_extent>(col, 0);
        auto tC = C.template slice<32, 32>(col, row);
        using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>;
        using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(tB0)>;
        auto sum32 = op.template get_destination_cooperative_tensor<AT, BT, float>();
        for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
            sum32[i] = 0.0f;
        }
        op.run(tA0, tB0, sum32);
        if (kTaps == 3u) {
            op.run(tA1, tB1, sum32);
            op.run(tA2, tB2, sum32);
        }
        sum32.store(tC);
    } else {
        auto eA0 = A0.slice(0, row);
        auto eA1 = A1.slice(0, row);
        auto eA2 = A2.slice(0, row);
        auto eB0 = B0.slice(col, 0);
        auto eB1 = B1.slice(col, 0);
        auto eB2 = B2.slice(col, 0);
        auto eC = C.slice(col, row);
        using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(eA0)>;
        using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(eB0)>;
        auto sum32 = op.template get_destination_cooperative_tensor<AT, BT, float>();
        for (uint16_t i = 0; i < sum32.get_capacity(); ++i) {
            sum32[i] = 0.0f;
        }
        op.run(eA0, eB0, sum32);
        if (kTaps == 3u) {
            op.run(eA1, eB1, sum32);
            op.run(eA2, eB2, sum32);
        }
        sum32.store(eC);
    }
}

template [[host_name("winograd_tap_sum_f16")]] [[kernel]]
decltype(winograd_tap_sum<half>) winograd_tap_sum<half>;
template [[host_name("winograd_tap_sum_f32")]] [[kernel]]
decltype(winograd_tap_sum<float>) winograd_tap_sum<float>;

// Inverse transform of one band: A^T y A, the bias, an optional residual, and one rounding into
// the destination, FP16, or FP32 for the encoder's residual stream past FP16's range, at the place
// OutputParams gives each stored channel. One thread per (stored channel in the slab, tile).
template <typename T>
[[kernel]] void winograd_output_transform(const device float* ys [[buffer(kOutputProduct)]],
                                          const device float* bias [[buffer(kOutputBias)]],
                                          device T* out [[buffer(kOutputTarget)]],
                                          const device T* residual [[buffer(kOutputResidual)]],
                                          constant OutputParams& p [[buffer(kOutputParams)]],
                                          uint3 thread_position_in_grid [[thread_position_in_grid]],
                                          uint3 threadgroup_position_in_grid
                                          [[threadgroup_position_in_grid]]) {
    const uint c = thread_position_in_grid.x;
    if (c >= p.slab_channels) {
        return;
    }
    const uint tw = threadgroup_position_in_grid.y;
    const uint zz = threadgroup_position_in_grid.z;
    const uint frame = zz / p.band_rows;
    const uint th = zz - frame * p.band_rows;

    const uint k = p.slab_start + c;
    const uint sub = k / p.group_channels;
    const uint channel = k - sub * p.group_channels;
    const uint dw = sub % p.stride_w;
    const uint dh = (sub / p.stride_w) % p.stride_h;
    const uint dt = sub / (p.stride_w * p.stride_h);
    const int out_frame = (int)(frame * p.stride_t + dt) - (int)p.drop_frames;
    if (out_frame < 0) {
        return;
    }

    // 32-bit offsets into the band's product and, below, into one output frame from a 64-bit
    // base: 64-bit integer arithmetic is emulated. The host checks both stay below 2^32 elements.
    const uint sp = p.band_rows * p.tile_cols;
    const uint plane = p.frames * sp * p.slab_channels;
    const device float* yp = ys + (frame * sp + th * p.tile_cols + tw) * p.slab_channels + c;
    float y[8][8];
    float g[6][8];
    float o[6];
    for (uint q = 0u; q < 8u; ++q) {
        for (uint s = 0u; s < 8u; ++s) {
            y[q][s] = yp[(q * 8u + s) * plane];
        }
    }
    // Contract the rows first so the store loop runs along columns.
    for (uint s = 0u; s < 8u; ++s) {
        WG_OUT8(y[0][s], y[1][s], y[2][s], y[3][s], y[4][s], y[5][s], y[6][s], y[7][s], o);
        for (uint m = 0u; m < 6u; ++m) {
            g[m][s] = o[m];
        }
    }

    const float b = bias[k];
    const bool add_residual = kResidualFlag != 0u;
    const uint out_row_elements = p.out_width * p.group_channels;
    const ulong frame_offset = (ulong)out_frame * p.out_height * out_row_elements + channel;
    device T* frame_out = out + frame_offset;
    const device T* frame_residual = residual + frame_offset;
    const uint depth_plane = p.stride_h * p.stride_w;
    for (uint m = 0u; m < 6u; ++m) {
        WG_OUT8(g[m][0], g[m][1], g[m][2], g[m][3], g[m][4], g[m][5], g[m][6], g[m][7], o);
        const uint row = (p.band_start + th) * 6u + m;
        if (p.space_to_depth != 0u) {
            // The strides divide (OutputParams). One frame stands for every time slot; several
            // place frame f in frame f / t, slot f % t.
            if (row >= p.height) {
                continue;
            }
            const bool frames = p.space_to_depth == 2u;
            const uint placed_frame = frames ? frame / p.stride_t : 0u;
            const uint first_slot = frames ? frame - placed_frame * p.stride_t : 0u;
            const uint slots = frames ? 1u : p.stride_t;
            device T* placed_out = out + (ulong)placed_frame * p.out_height * out_row_elements;
            const device T* placed_residual =
                residual + (ulong)placed_frame * p.out_height * out_row_elements;
            const uint out_y = row / p.stride_h;
            const uint sub_y = row - out_y * p.stride_h;
            for (uint n = 0u; n < 6u; ++n) {
                const uint col = tw * 6u + n;
                if (col >= p.width) {
                    continue;
                }
                const uint out_x = col / p.stride_w;
                const uint sub = sub_y * p.stride_w + (col - out_x * p.stride_w);
                const uint base = (out_y * p.out_width + out_x) * p.group_channels +
                                  k * p.stride_t * depth_plane + sub;
                for (uint slot = first_slot; slot < first_slot + slots; ++slot) {
                    const uint index = base + slot * depth_plane;
                    float value = o[n] + b;
                    if (add_residual) {
                        value += (float)placed_residual[index];
                    }
                    placed_out[index] = T(value);
                }
            }
            continue;
        }
        if (p.subsample != 0u) {
            // A strided convolution's outputs: the rows and columns of the kept phases, at their
            // strides' fraction of the position (OutputParams).
            if (row >= p.height || row % p.stride_h != p.row_phase) {
                continue;
            }
            const uint rbase = (row / p.stride_h) * out_row_elements;
            for (uint n = 0u; n < 6u; ++n) {
                const uint col = tw * 6u + n;
                if (col >= p.width || col % p.stride_w != p.column_phase) {
                    continue;
                }
                const uint index = rbase + (col / p.stride_w) * p.group_channels;
                float value = o[n] + b;
                if (add_residual) {
                    value += (float)frame_residual[index];
                }
                frame_out[index] = T(value);
            }
            continue;
        }
        const int out_row = (int)(row * p.stride_h + dh) - (int)p.drop_rows;
        if (row >= p.height || out_row < 0) {
            continue;
        }
        const uint rbase = (uint)out_row * out_row_elements;
        for (uint n = 0u; n < 6u; ++n) {
            const uint col = tw * 6u + n;
            if (col >= p.width) {
                continue;
            }
            const uint index = rbase + (col * p.stride_w + dw) * p.group_channels;
            float value = o[n] + b;
            if (add_residual) {
                value += (float)frame_residual[index];
            }
            frame_out[index] = T(value);
        }
    }
}

template [[host_name("winograd_output_transform")]] [[kernel]]
decltype(winograd_output_transform<half>) winograd_output_transform<half>;
template [[host_name("winograd_output_transform_f32")]] [[kernel]]
decltype(winograd_output_transform<float>) winograd_output_transform<float>;
