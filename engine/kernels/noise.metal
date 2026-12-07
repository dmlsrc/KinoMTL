// The torch-mps normal-noise stream: Philox4x32-10 and Box-Muller, reproducing PyTorch 2.13.0's
// MPS `normal` stream bit for bit.
//
// Ported from PyTorch's c10/metal/random.h and aten/src/ATen/native/mps/kernels/Distributions.metal
// at commit cf30153c4c131c8164ee7798e5022d810682e2cb (BSD-style license; see
// THIRD_PARTY_LICENSES.md). The seed, the stream offset and the count are run-time parameters, and
// the output type is a kernel name.
//
// Safe math: the transform calls precise log, sqrt and sincos itself.
#include <metal_stdlib>

#include "engine/kernels/noise.h"

using namespace metal;
using namespace kinomtl::kernels::noise;

inline uint2 torch_splitlong(ulong value) { return uint2(value >> 32, value & 0xfffffffful); }

inline uint2 torch_mulhilo(uint a, uint b) {
    ulong product = static_cast<ulong>(a) * b;
    return torch_splitlong(product);
}

inline uint4 torch_single_round(uint4 counter, uint2 key) {
    constexpr uint PHILOX_SA = 0xD2511F53;
    constexpr uint PHILOX_SB = 0xCD9E8D57;
    uint2 result_0 = torch_mulhilo(PHILOX_SA, counter.x);
    uint2 result_1 = torch_mulhilo(PHILOX_SB, counter.z);
    return uint4(result_1.x ^ counter.y ^ key.x, result_1.y, result_0.x ^ counter.w ^ key.y,
                 result_0.y);
}

// Ten rounds, as PyTorch runs them: the loop applies nine, each followed by a key step.
inline uint4 torch_multiple_rounds(uint4 counter, uint2 key, uint rounds) {
    constexpr uint2 PHILOX_10 = uint2(0x9E3779B9, 0xBB67AE85);
    for (uint round = 0; round < rounds - 1; ++round) {
        counter = torch_single_round(counter, key);
        key += PHILOX_10;
    }
    return counter;
}

inline uint4 torch_philox(ulong seed, ulong index) {
    uint4 counter = uint4(0);
    counter.zw = torch_splitlong(index);
    return torch_multiple_rounds(counter, torch_splitlong(seed), 10);
}

inline float torch_uniform(uint value) {
    constexpr float SCALE = 4.6566127342e-10f;
    return static_cast<float>(value & 0x7fffffffu) * SCALE;
}

inline float2 torch_box_muller(uint2 raw) {
    constexpr float EPSILON = metal::numeric_limits<float>::epsilon();
    float uniform_1 = metal::max(torch_uniform(raw.x), EPSILON);
    float uniform_2 = torch_uniform(raw.y);
    float radius = metal::precise::sqrt(-2.0f * metal::precise::log(uniform_1));
    float cosine;
    float sine = metal::precise::sincos(2.0f * M_PI_F * uniform_2, cosine);
    return radius * float2(cosine, sine);
}

constant uint kPlaced [[function_constant(kPlacedConstant)]];

// An element of a placed draw's [channels, frames, height, width] order. Every index is below the
// draw's count, under 2^31.
struct Element {
    uint c, f, y, x;
};

// Element i, from its index: the divisions a thread makes once.
inline Element element_of(uint i, constant Placement& place) {
    Element e;
    e.x = i % place.width;
    const uint rows = i / place.width;
    e.y = rows % place.height;
    const uint planes = rows / place.height;
    e.f = planes % place.frames;
    e.c = planes / place.frames;
    return e;
}

// The element after `e`, counted on.
inline void step(thread Element& e, constant Placement& place) {
    if (++e.x == place.width) {
        e.x = 0u;
        if (++e.y == place.height) {
            e.y = 0u;
            if (++e.f == place.frames) {
                e.f = 0u;
                ++e.c;
            }
        }
    }
}

// Where element e goes (Placement), in shifts and masks of the power-of-two patch.
inline uint place_of(Element e, constant Placement& place) {
    const uint s = place.patch_shift;
    const uint mask = (1u << s) - 1u;
    const uint row = (e.f * (place.height >> s) + (e.y >> s)) * (place.width >> s) + (e.x >> s);
    return ((row * place.channels + e.c) << (2u * s)) + ((e.x & mask) << s) + (e.y & mask);
}

// Thread i writes normals 4 i to 4 i + 3 from Philox block offset + i, the last block's tail
// clipped to the count.
template <typename T>
[[kernel]] void kinomtl_torch_mps_normal(device T* output [[buffer(kNormalOutput)]],
                                         constant NormalParams& p [[buffer(kNormalParams)]],
                                         constant Placement& place [[buffer(kNormalPlacement)]],
                                         uint thread_index [[thread_position_in_grid]]) {
    const uint base = thread_index * kBlockWidth;
    if (base >= p.count) {
        return;
    }
    const ulong seed = (static_cast<ulong>(p.seed_high) << 32) | p.seed_low;
    const ulong offset = (static_cast<ulong>(p.offset_high) << 32) | p.offset_low;
    const uint4 raw = torch_philox(seed, offset + thread_index);
    const float2 normal_a = torch_box_muller(raw.xy);
    const float2 normal_b = torch_box_muller(raw.zw);
    const float values[4] = {normal_a.x, normal_a.y, normal_b.x, normal_b.y};
    const uint count = metal::min(kBlockWidth, p.count - base);
    if (kPlaced == 0u) {
        for (uint index = 0; index < count; ++index) {
            output[base + index] = static_cast<T>(values[index]);
        }
        return;
    }
    Element e = element_of(base, place);
    for (uint index = 0; index < count; ++index) {
        output[place_of(e, place)] = static_cast<T>(values[index]);
        step(e, place);
    }
}

template [[host_name("kinomtl_torch_mps_normal_f32")]] [[kernel]]
decltype(kinomtl_torch_mps_normal<float>) kinomtl_torch_mps_normal<float>;
template [[host_name("kinomtl_torch_mps_normal_f16")]] [[kernel]]
decltype(kinomtl_torch_mps_normal<half>) kinomtl_torch_mps_normal<half>;

// MLX's keyed normal stream: mx.random.normal(shape, dtype, key) as MLX v0.32.4 computes it in
// BF16 or FP16 (mlx/random.cpp, backend/metal/kernels/random.metal and kernels/erf.h at 36969c0;
// MIT, Apple; see THIRD_PARTY_LICENSES.md). Threefry2x32 with 20 rounds makes the uniform bits;
// each word becomes an FP32 uniform on [nextafter(-1, 0), 1) by MLX's separate operations, each
// rounded; MLX's FP32 erfinv maps it, and the result is rounded to the dtype and multiplied by
// sqrt(2) rounded to the dtype, in the dtype. Every step is exact or rounded once, as MLX's
// kernels round it, so the draws are MLX's bit for bit.
inline uint2 mlx_threefry2x32(uint2 key, uint2 count) {
    constexpr uint rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
    const uint ks[3] = {key.x, key.y, key.x ^ key.y ^ 0x1BD11BDAu};
    uint2 v = uint2(count.x + ks[0], count.y + ks[1]);
    for (uint i = 0; i < 5; ++i) {
        for (uint r : rotations[i % 2]) {
            v.x += v.y;
            v.y = (v.y << r) | (v.y >> (32u - r));
            v.y ^= v.x;
        }
        v.x += ks[(i + 1) % 3];
        v.y += ks[(i + 2) % 3] + i + 1;
    }
    return v;
}

inline float mlx_erfinv(float a) {
    float t = metal::fma(a, 0.0f - a, 1.0f);
    t = metal::log(t);
    float p;
    if (metal::abs(t) > 6.125f) {
        p = 3.03697567e-10f;
        p = metal::fma(p, t, 2.93243101e-8f);
        p = metal::fma(p, t, 1.22150334e-6f);
        p = metal::fma(p, t, 2.84108955e-5f);
        p = metal::fma(p, t, 3.93552968e-4f);
        p = metal::fma(p, t, 3.02698812e-3f);
        p = metal::fma(p, t, 4.83185798e-3f);
        p = metal::fma(p, t, -2.64646143e-1f);
        p = metal::fma(p, t, 8.40016484e-1f);
    } else {
        p = 5.43877832e-9f;
        p = metal::fma(p, t, 1.43285448e-7f);
        p = metal::fma(p, t, 1.22774793e-6f);
        p = metal::fma(p, t, 1.12963626e-7f);
        p = metal::fma(p, t, -5.61530760e-5f);
        p = metal::fma(p, t, -1.47697632e-4f);
        p = metal::fma(p, t, 2.31468678e-3f);
        p = metal::fma(p, t, 1.15392581e-2f);
        p = metal::fma(p, t, -2.32015476e-1f);
        p = metal::fma(p, t, 8.86226892e-1f);
    }
    return a * p;
}

// Normal i of the key's draw, drawn in D, BF16 or FP16, from word i of its random bits.
template <typename D>
inline float mlx_normal(uint i, constant MlxParams& p) {
    const uint2 key = uint2(p.key_0, p.key_1);
    const uint half_count = p.count / 2u;
    uint word;
    if (i < p.rows) {
        // An odd count's last pair counts (j, 0), as MLX's drop_last does.
        const bool last = (p.count & 1u) != 0u && i == half_count;
        word = mlx_threefry2x32(key, uint2(i, last ? 0u : i + p.rows)).x;
    } else {
        const uint j = i - p.rows;
        word = mlx_threefry2x32(key, uint2(j, j + p.rows)).y;
    }
    // uniform(): bits / float32(UINT32_MAX), which is 2^32, at most nextafter(1, 0), then
    // range * u + low with range 1 - nextafter(-1, 0), which rounds to 2.
    float u = static_cast<float>(word) / 4294967296.0f;
    u = metal::min(u, 0x1.fffffep-1f);
    u = 2.0f * u + (-0x1.fffffep-1f);
    const D erfinv = static_cast<D>(mlx_erfinv(u));
    // sqrt(2) rounded to BF16 or FP16 is 1.4140625 in both; the product of two such values is
    // exact in FP32, so its one rounding to D is D's own multiply.
    return static_cast<float>(static_cast<D>(static_cast<float>(erfinv) * 1.4140625f));
}

// In order, thread i writes normal i; placed, thread t writes normals kMlxPlacedPerThread t on,
// stepping from the first one's place. T is the storage type.
template <typename T, typename D>
[[kernel]] void kinomtl_mlx_normal(device T* output [[buffer(kMlxOutput)]],
                                   constant MlxParams& p [[buffer(kMlxParams)]],
                                   constant Placement& place [[buffer(kMlxPlacement)]],
                                   uint t [[thread_position_in_grid]]) {
    if (kPlaced == 0u) {
        if (t < p.count) {
            output[t] = static_cast<T>(mlx_normal<D>(t, p));
        }
        return;
    }
    const uint first = t * kMlxPlacedPerThread;
    if (first >= p.count) {
        return;
    }
    Element e = element_of(first, place);
    const uint last = metal::min(first + kMlxPlacedPerThread, p.count);
    for (uint i = first; i < last; ++i) {
        output[place_of(e, place)] = static_cast<T>(mlx_normal<D>(i, p));
        step(e, place);
    }
}

// Draw type, then storage: BF16 values, as generation draws them, into F32 or F16 latents; FP16
// values into F16, or F32 for comparisons.
template [[host_name("kinomtl_mlx_normal_bf16_f32")]] [[kernel]]
decltype(kinomtl_mlx_normal<float, bfloat>) kinomtl_mlx_normal<float, bfloat>;
template [[host_name("kinomtl_mlx_normal_bf16_f16")]] [[kernel]]
decltype(kinomtl_mlx_normal<half, bfloat>) kinomtl_mlx_normal<half, bfloat>;
template [[host_name("kinomtl_mlx_normal_f16_f16")]] [[kernel]]
decltype(kinomtl_mlx_normal<half, half>) kinomtl_mlx_normal<half, half>;
template [[host_name("kinomtl_mlx_normal_f16_f32")]] [[kernel]]
decltype(kinomtl_mlx_normal<float, half>) kinomtl_mlx_normal<float, half>;
