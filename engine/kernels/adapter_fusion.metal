// Ordered FP32 low-rank products with one base read and one final store. The 8x8 fragment
// coordinates follow Apple MLX's STEEL GEMM layout at 8bbef75910e962be74b03c29d9faa336c6745508
// (MIT, Copyright (c) 2024 Apple Inc.; see THIRD_PARTY_LICENSES.md). Four SIMD groups cover a
// 64x32 output tile. The largest product is staged in 16-wide chunks; other products fold one
// fragment at a time, keeping register use below a second full tile. Ranks and term counts are
// bounded by the host; odd tails are zero-padded without reading outside either factor.
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

#include "engine/kernels/adapter_fusion.h"
#include "engine/kernels/f8.h"

// Each strength multiply rounds in FP32 before its addition to the accumulated weight.
// Explicit matrix multiply-accumulates retain their fused arithmetic.
#pragma clang fp contract(off)

using namespace metal;
using namespace kinomtl::kernels::adapter_fusion;

constant uint base_type [[function_constant(kBaseType)]];
constant uint output_type [[function_constant(kOutputType)]];
constant uint transposed [[function_constant(kTransposed)]];
constant uint term_count [[function_constant(kTermCount)]];
constant uint check_output [[function_constant(kCheck)]];
constant uint rows [[function_constant(kRows)]];
constant uint columns [[function_constant(kColumns)]];
constant uint down_types [[function_constant(kDownTypes)]];
constant uint up_types [[function_constant(kUpTypes)]];
constant uint rank0 [[function_constant(kRank0)]];
constant uint rank1 [[function_constant(kRank1)]];
constant uint rank2 [[function_constant(kRank2)]];
constant uint rank3 [[function_constant(kRank3)]];
constant uint rank4 [[function_constant(kRank4)]];
constant uint rank5 [[function_constant(kRank5)]];
constant uint rank6 [[function_constant(kRank6)]];
constant uint rank7 [[function_constant(kRank7)]];

inline uint term_rank(uint index) {
    switch (index) {
        case 0:
            return rank0;
        case 1:
            return rank1;
        case 2:
            return rank2;
        case 3:
            return rank3;
        case 4:
            return rank4;
        case 5:
            return rank5;
        case 6:
            return rank6;
        default:
            return rank7;
    }
}

inline float read_value(const device void* source, uint at, uint type) {
    if (type == 0) return static_cast<const device float*>(source)[at];
    if (type == 1) return float(static_cast<const device half*>(source)[at]);
    return as_type<float>(uint(static_cast<const device ushort*>(source)[at]) << 16);
}

// A base value: base types 3 and 4 are F8, E4M3 and E5M2, read as their F16 weights with the
// base's scale (scaled_f16); the others as read_value reads them.
inline float read_base(const device void* base, uint at, float scale) {
    if (base_type == 3u) {
        return scaled_f16(f8_e4m3{static_cast<const device uchar*>(base)[at]}, scale);
    }
    if (base_type == 4u) {
        return scaled_f16(f8_e5m2{static_cast<const device uchar*>(base)[at]}, scale);
    }
    return read_value(base, at, base_type);
}

constant uint destination_layout [[function_constant(kDestinationLayout)]];
constant uint destination_blocks [[function_constant(kDestinationBlocks)]];

inline uint destination_offset(uint at) {
    const uint row = at / columns;
    const uint column = at % columns;
    if (destination_layout == 1) return column * rows + row;
    if (destination_layout == 2) {
        const uint width = columns / destination_blocks;
        return (column / width) * rows * width + row * width + column % width;
    }
    return at;
}

inline float store_value(device void* destination, uint at, float value) {
    at = destination_offset(at);
    if (output_type == 0) {
        static_cast<device float*>(destination)[at] = value;
        return value;
    }
    const half narrowed = half(value);
    static_cast<device half*>(destination)[at] = narrowed;
    return float(narrowed);
}

inline float factor_a(constant Term& term, uint row, uint k, uint t) {
    if (row >= rows || k >= term_rank(t)) return 0.0f;
    return transposed != 0 ? read_value(reinterpret_cast<const device void*>(term.down),
                                        k * rows + row, ((down_types >> (2 * t)) & 3))
                           : read_value(reinterpret_cast<const device void*>(term.up),
                                        row * term_rank(t) + k, ((up_types >> (2 * t)) & 3));
}

inline float factor_b(constant Term& term, uint k, uint column, uint t) {
    if (column >= columns || k >= term_rank(t)) return 0.0f;
    return transposed != 0 ? read_value(reinterpret_cast<const device void*>(term.up),
                                        column * term_rank(t) + k, ((up_types >> (2 * t)) & 3))
                           : read_value(reinterpret_cast<const device void*>(term.down),
                                        k * columns + column, ((down_types >> (2 * t)) & 3));
}

constant uint main_term [[function_constant(kMainTerm)]];
constant uint main_copies [[function_constant(kMainCopies)]];

template <typename T, ushort Count>
struct alignas(sizeof(T)) FactorValues {
    T values[Count];
};

// Full, contiguous chunks use one vector read. BF16 needs only the high half of each already
// zeroed FP32 staging word; F16 and F32 widen without narrowing their range or precision.
template <ushort Count>
inline void stage_values(const device void* source, uint at, threadgroup float* destination,
                         uint type) {
    if (type == 0) {
        const auto values = *reinterpret_cast<const device FactorValues<float, Count>*>(
            static_cast<const device float*>(source) + at);
#pragma clang loop unroll(full)
        for (ushort e = 0; e < Count; ++e) destination[e] = values.values[e];
    } else {
        const auto values = *reinterpret_cast<const device FactorValues<ushort, Count>*>(
            static_cast<const device ushort*>(source) + at);
#pragma clang loop unroll(full)
        for (ushort e = 0; e < Count; ++e) {
            if (type == 2)
                reinterpret_cast<threadgroup ushort*>(destination)[2 * e + 1] = values.values[e];
            else
                destination[e] = float(as_type<half>(values.values[e]));
        }
    }
}

// Raw BF16 factors fit in the existing staging storage after the main product.
template <ushort Count>
inline void stage_bf16(const device ushort* source, uint at, threadgroup ushort* destination) {
    const auto values = *reinterpret_cast<const device FactorValues<ushort, Count>*>(source + at);
#pragma clang loop unroll(full)
    for (ushort e = 0; e < Count; ++e) destination[e] = values.values[e];
}

inline void staged_fusion(constant Term* terms, const device void* base, float base_scale,
                          device void* output, device atomic_uint* failure, uint2 group, ushort sg,
                          ushort lane, threadgroup float* as, threadgroup float* bs) {
    const uint fm = ((lane / 4) & 4) + ((lane / 2) % 4);
    const uint fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const uint local_row = (sg / 2) * 8 + fm;
    const uint local_column = (sg % 2) * 8 + fn;
    const uint first_row = group.y * 64;
    const uint first_column = group.x * 32;
    const uint tid = uint(sg) * 32 + lane;
    const uint rank = term_rank(main_term);
    const uint other = main_term == 0 ? 1u : 0u;
    const uint secondary_rank = term_rank(other);
    // At rank 32, packed factors need 2304 A slots and 1152 B slots of BF16.
    // The existing staging arrays hold 2560 and 1280 of these 16-bit slots.
    const bool stage_secondary =
        term_count == 2 && main_copies != 3 && rank > 64 && transposed == 0 && rows % 64 == 0 &&
        columns % 32 == 0 && (secondary_rank == 16 || secondary_rank == 32) &&
        ((down_types >> (2 * other)) & 3) == 2 && ((up_types >> (2 * other)) & 3) == 2;
    threadgroup ushort* secondary_a = reinterpret_cast<threadgroup ushort*>(as);
    threadgroup ushort* secondary_b = reinterpret_cast<threadgroup ushort*>(bs);
    const uint secondary_a_stride = secondary_rank + 4;

    const uint a_type = ((transposed != 0 ? down_types : up_types) >> (main_term * 2)) & 3;
    const uint b_type = ((transposed != 0 ? up_types : down_types) >> (main_term * 2)) & 3;
    constant Term& term = terms[main_term];
    const device void* a_source =
        reinterpret_cast<const device void*>(transposed != 0 ? term.down : term.up);
    const device void* b_source =
        reinterpret_cast<const device void*>(transposed != 0 ? term.up : term.down);
    if (a_type == 2) {
        for (uint z = tid; z < 1280; z += 128) as[z] = 0.0f;
    }
    if (b_type == 2) {
        for (uint z = tid; z < 640; z += 128) bs[z] = 0.0f;
    }
    simdgroup_float8x8 sum[4][2];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) sum[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < rank && k0 < kMaximumRank; k0 += 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rows % 64 == 0 && (rank % 16 == 0 || k0 + 16 <= rank)) {
            const uint index = tid * 8;
            const uint r = transposed != 0 ? index % 64 : index / 16;
            const uint k = transposed != 0 ? index / 64 : index % 16;
            const uint destination = transposed != 0 ? k * 68 + r : r * 20 + k;
            const uint source =
                transposed != 0 ? (k0 + k) * rows + first_row + r : (first_row + r) * rank + k0 + k;
            stage_values<8>(a_source, source, as + destination, a_type);
        } else {
#pragma clang loop unroll(full)
            for (uint e = 0; e < 8; ++e) {
                const uint index = tid * 8 + e;
                const uint r = transposed != 0 ? index % 64 : index / 16;
                const uint k = transposed != 0 ? index / 64 : index % 16;
                const uint destination = transposed != 0 ? k * 68 + r : r * 20 + k;
                const uint source = transposed != 0 ? (k0 + k) * rows + first_row + r
                                                    : (first_row + r) * rank + k0 + k;
                const bool valid =
                    (rows % 64 == 0 || first_row + r < rows) && (rank % 16 == 0 || k0 + k < rank);
                if (a_type == 2) {
                    reinterpret_cast<threadgroup ushort*>(as)[2 * destination + 1] =
                        valid ? static_cast<const device ushort*>(a_source)[source] : ushort(0);
                } else {
                    as[destination] = valid ? read_value(a_source, source, a_type) : 0.0f;
                }
            }
        }
        if (columns % 32 == 0 && (rank % 16 == 0 || k0 + 16 <= rank)) {
            const uint index = tid * 4;
            const uint k = transposed != 0 ? index % 16 : index / 32;
            const uint c = transposed != 0 ? index / 16 : index % 32;
            const uint destination = transposed != 0 ? c * 20 + k : k * 36 + c;
            const uint source = transposed != 0 ? (first_column + c) * rank + k0 + k
                                                : (k0 + k) * columns + first_column + c;
            stage_values<4>(b_source, source, bs + destination, b_type);
        } else {
#pragma clang loop unroll(full)
            for (uint e = 0; e < 4; ++e) {
                const uint index = tid * 4 + e;
                const uint k = transposed != 0 ? index % 16 : index / 32;
                const uint c = transposed != 0 ? index / 16 : index % 32;
                const uint destination = transposed != 0 ? c * 20 + k : k * 36 + c;
                const uint source = transposed != 0 ? (first_column + c) * rank + k0 + k
                                                    : (k0 + k) * columns + first_column + c;
                const bool valid = (columns % 32 == 0 || first_column + c < columns) &&
                                   (rank % 16 == 0 || k0 + k < rank);
                if (b_type == 2) {
                    reinterpret_cast<threadgroup ushort*>(bs)[2 * destination + 1] =
                        valid ? static_cast<const device ushort*>(b_source)[source] : ushort(0);
                } else {
                    bs[destination] = valid ? read_value(b_source, source, b_type) : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint kk = 0; kk < 16; kk += 8) {
            simdgroup_float8x8 a[4], b[2];
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint r = local_row + i * 16;
                a[i].thread_elements()[0] =
                    transposed != 0 ? as[(kk + fn) * 68 + r] : as[r * 20 + kk + fn];
                a[i].thread_elements()[1] =
                    transposed != 0 ? as[(kk + fn + 1) * 68 + r] : as[r * 20 + kk + fn + 1];
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                const uint c = local_column + j * 16;
                b[j].thread_elements()[0] =
                    transposed != 0 ? bs[c * 20 + kk + fm] : bs[(kk + fm) * 36 + c];
                b[j].thread_elements()[1] =
                    transposed != 0 ? bs[(c + 1) * 20 + kk + fm] : bs[(kk + fm) * 36 + c + 1];
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
#pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j) {
                    const uint column = (i % 2) != 0 ? 1 - j : j;
                    simdgroup_multiply_accumulate(sum[i][column], a[i], b[column], sum[i][column]);
                }
        }
    }
    if (stage_secondary) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device ushort* secondary_up = reinterpret_cast<const device ushort*>(terms[other].up);
        const device ushort* secondary_down =
            reinterpret_cast<const device ushort*>(terms[other].down);
        for (uint index = tid * 8; index < 64 * secondary_rank; index += 128 * 8) {
            const uint r = index / secondary_rank;
            const uint k = index % secondary_rank;
            stage_bf16<8>(secondary_up, (first_row + r) * secondary_rank + k,
                          secondary_a + r * secondary_a_stride + k);
        }
        for (uint index = tid * 4; index < secondary_rank * 32; index += 128 * 4) {
            const uint k = index / 32;
            const uint c = index % 32;
            stage_bf16<4>(secondary_down, k * columns + first_column + c, secondary_b + k * 36 + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uint r = first_row + local_row + i * 16;
        // A two-term stack can reuse the small term's A fragments across both tile columns.
        // Longer stacks load one fragment at a time to keep register use bounded.
        simdgroup_float8x8 cached_a[8];
        if (term_count == 2 && main_copies != 3 && !stage_secondary) {
            const uint other = 1 - main_term;
#pragma clang loop unroll(full)
            for (uint k = 0; k < 64; k += 8) {
                if (k >= term_rank(other)) continue;
                cached_a[k / 8].thread_elements()[0] = factor_a(terms[other], r, k + fn, other);
                cached_a[k / 8].thread_elements()[1] = factor_a(terms[other], r, k + fn + 1, other);
            }
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            const uint c = first_column + local_column + j * 16;
            float2 fused(
                r < rows && c < columns ? read_base(base, r * columns + c, base_scale) : 0.0f,
                r < rows && c + 1 < columns ? read_base(base, r * columns + c + 1, base_scale)
                                            : 0.0f);
#pragma clang loop unroll(full)
            for (uint t = 0; t < kMaximumTerms; ++t) {
                if (t >= term_count) continue;
                // Identical immutable factors share the product, while every requested scale
                // still folds in its original position and with its original rounding.
                if ((main_copies & (1u << t)) != 0) {
                    for (uint e = 0; e < 2; ++e)
                        fused[e] += sum[i][j].thread_elements()[e] * terms[t].scale;
                } else {
                    simdgroup_float8x8 product = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
                    for (uint k = 0; k < 64; k += 8) {
                        if (k >= term_rank(t)) continue;
                        simdgroup_float8x8 a, b;
                        if (stage_secondary) {
                            const uint ar = r - first_row;
                            a.thread_elements()[0] = as_type<float>(
                                uint(secondary_a[ar * secondary_a_stride + k + fn]) << 16);
                            a.thread_elements()[1] = as_type<float>(
                                uint(secondary_a[ar * secondary_a_stride + k + fn + 1]) << 16);
                        } else if (term_count == 2) {
                            a = cached_a[k / 8];
                        } else {
                            a.thread_elements()[0] = factor_a(terms[t], r, k + fn, t);
                            a.thread_elements()[1] = factor_a(terms[t], r, k + fn + 1, t);
                        }
                        if (stage_secondary) {
                            const uint bc = c - first_column;
                            b.thread_elements()[0] =
                                as_type<float>(uint(secondary_b[(k + fm) * 36 + bc]) << 16);
                            b.thread_elements()[1] =
                                as_type<float>(uint(secondary_b[(k + fm) * 36 + bc + 1]) << 16);
                        } else {
                            b.thread_elements()[0] = factor_b(terms[t], k + fm, c, t);
                            b.thread_elements()[1] = factor_b(terms[t], k + fm, c + 1, t);
                        }
                        simdgroup_multiply_accumulate(product, a, b, product);
                    }
                    for (uint e = 0; e < 2; ++e)
                        fused[e] += product.thread_elements()[e] * terms[t].scale;
                }
            }
            for (uint e = 0; e < 2; ++e) sum[i][j].thread_elements()[e] = fused[e];
        }
    }
    bool finite = true;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uint r = first_row + local_row + i * 16;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            const uint c = first_column + local_column + j * 16;
            for (uint e = 0; e < 2; ++e) {
                if (r < rows && c + e < columns) {
                    const float stored =
                        store_value(output, r * columns + c + e, sum[i][j].thread_elements()[e]);
                    if (check_output != 0) finite &= isfinite(stored);
                }
            }
        }
    }
    if (check_output != 0 && simd_any(!finite) && lane == 0)
        atomic_store_explicit(failure, 1u, memory_order_relaxed);
}

kernel void kinomtl_adapter_fusion(
    constant Term* terms [[buffer(kTerms)]], const device void* base [[buffer(kBase)]],
    constant float& base_scale [[buffer(kBaseScale)]], device void* output [[buffer(kOutput)]],
    device atomic_uint* failure [[buffer(kFailure)]], uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (term_count != 0) {
        threadgroup float as[1280];
        threadgroup float bs[640];
        staged_fusion(terms, base, base_scale, output, failure, group, sg, lane, as, bs);
        return;
    }
    const uint fm = (lane / 4 & 4) + (lane / 2 % 4);
    const uint fn = (lane / 4 & 2) * 2 + (lane % 2) * 2;
    const uint row = group.y * 64 + (sg / 2) * 8;
    const uint column = group.x * 32 + (sg % 2) * 8;
    float2 fused[4][2];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 2; ++j) {
            const uint r = row + fm + i * 16;
            const uint c = column + fn + j * 16;
            fused[i][j] = float2(
                r < rows && c < columns ? read_base(base, r * columns + c, base_scale) : 0.0f,
                r < rows && c + 1 < columns ? read_base(base, r * columns + c + 1, base_scale)
                                            : 0.0f);
        }
    }
    bool finite = true;
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 2; ++j) {
            const uint r = row + fm + i * 16;
            const uint c = column + fn + j * 16;
            for (uint e = 0; e < 2; ++e) {
                if (r < rows && c + e < columns) {
                    const float stored = store_value(output, r * columns + c + e, fused[i][j][e]);
                    if (check_output != 0) finite &= isfinite(stored);
                }
            }
        }
    }
    if (check_output != 0 && simd_any(!finite) && lane == 0)
        atomic_store_explicit(failure, 1u, memory_order_relaxed);
}

kernel void kinomtl_adapter_check(const device void* value [[buffer(kOutput)]],
                                  device atomic_uint* failure [[buffer(kFailure)]],
                                  constant Params& p [[buffer(kParams)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    bool finite = true;
    for (uint offset = tid; offset < 4096; offset += 256) {
        const ulong index = ulong(group) * 4096 + offset;
        if (index < p.rows) finite &= isfinite(read_value(value, uint(index), output_type));
    }
    if (simd_any(!finite) && lane == 0) atomic_store_explicit(failure, 1u, memory_order_relaxed);
}
