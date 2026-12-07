// The torch-mps noise stream against PyTorch 2.13.0's MPS `normal` stream, which it must reproduce
// bit for bit, so the stated tolerance is zero. Each draw below is pinned to PyTorch's by the
// SHA-256 of its FP32 values, and the first draw's values are written out here. The BF16 pins hash
// the draws in BF16, each FP32 normal rounded to nearest even; this test rounds KinoMTL's FP32
// draws the same way. Two places no pin reaches are checked against recorded values: a uniform
// floored at FP32's epsilon, and a seed and a position above 2^32. Also: a draw's F16 values are
// its FP32 values rounded once, and nothing past its count is written; a stream started at a saved
// position, or advanced past draws it skips, continues as the uninterrupted stream does; and a draw
// KinoMTL cannot make leaves the stream where it was.
//
// MLX's keyed stream: MLX's key of a seed, and its split, whose words are the Threefry outputs
// MLX's own tests pin (tests/random_tests.cpp at v0.32.4, from JAX's Threefry 2x32), as are the
// word layouts of an odd and an even count; each draw's values BF16 and within one BF16 step of the
// same arithmetic on the CPU (std::log for Metal's precise log, nothing else differing), most of
// them equal, an odd count's last word by MLX's rule; a stream's draws are its key's splits in
// turn, F16 the same values, a resumed or advanced stream continues as the uninterrupted one, and
// the stream names MLX's backend and profile. Drawn in FP16, as mx.random.normal(shape, float16)
// draws: the same words through the same steps rounded to FP16 instead, within one FP16 step of
// the CPU's, most of them equal, and pinned by the SHA-256 of their bits to MLX v0.32.4's own
// draws of seed 42's stream; an F32 output holds the same values, and the type of one draw does
// not move the stream.
//
// A patchified draw, [channels, frames, height, width] in element order stored as rows of
// channels * patch^2, holds the in-order draw's values where LTX's space-to-depth puts them,
// element (c, f, y, x) in row (f * height / patch + y / patch) * width / patch + x / patch,
// channel c * patch^2 + (x % patch) * patch + y % patch, the patch a power of two, on both
// streams; patches that do not fit their output are refused before anything is drawn.
#include "engine/kernels/noise.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <limits>
#include <print>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;

// Seed 42's first 17 normals, as float bits (hexadecimal 0x1.c19ea6p+0 and on).
constexpr std::array<std::uint32_t, 17> kSeed42First17 = {
    0x3fe0cf53, 0xbe81fc05, 0xbf7e23e8, 0xbf26c683, 0xbef725c0, 0xbe49f37e,
    0x3efd1c53, 0x3e89db45, 0x3fc799be, 0x3f75b6a6, 0xbf8689cc, 0xbf14b592,
    0xbf9fefce, 0xbfa4b21c, 0x3f5e7391, 0xbfc2a10d, 0xbe6114c8,
};

std::string sha256_hex(const std::vector<float>& values) {
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest;
    CC_SHA256(values.data(), static_cast<CC_LONG>(values.size() * sizeof(float)), digest.data());
    std::string text;
    for (const unsigned char value : digest) {
        text += std::format("{:02x}", value);
    }
    return text;
}

// An FP32 value rounded to BF16, to nearest even, and widened back.
float round_bf16(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return std::bit_cast<float>(bits & 0xffff0000u);
}

std::vector<float> rounded_bf16(const std::vector<float>& values) {
    std::vector<float> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = round_bf16(values[i]);
    }
    return out;
}

struct Draw {
    Buffer buffer;
    std::int64_t count;
};

// One draw of `count` normals from `stream`, committed and finished, as `options` makes it, in
// order or into rows [count / width, width].
std::vector<float> draw(runtime::Gpu& gpu, kernels::NoiseStream& stream, std::int64_t count,
                        DType dtype = DType::f32, const kernels::NormalDraw& options = {},
                        std::int64_t width = 0) {
    Buffer buffer = gpu.new_buffer(static_cast<std::size_t>(count) * runtime::dtype_size(dtype),
                                   Storage::shared, Residency::activations, "noise draw");
    std::ranges::fill(buffer.bytes().write(), std::byte{0xff});
    runtime::CommandBuffer commands = gpu.begin("noise test");
    const runtime::TensorView output = width == 0
                                           ? runtime::view(buffer, dtype, {count})
                                           : runtime::view(buffer, dtype, {count / width, width});
    stream.normal(commands, output, options);
    gpu.wait(gpu.commit(commands));
    std::vector<float> values(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = dtype == DType::f32 ? buffer.bytes().load<float>(i)
                                        : static_cast<float>(buffer.bytes().load<_Float16>(i));
    }
    return values;
}

void check_first_values(runtime::Gpu& gpu, const kernels::TorchMpsNormal& kernel) {
    kernels::NoiseStream stream(kernel, 42);
    const std::vector<float> values = draw(gpu, stream, 17);
    for (std::size_t i = 0; i < values.size(); ++i) {
        KINOMTL_EXPECT(std::bit_cast<std::uint32_t>(values[i]) == kSeed42First17[i],
                       "seed 42's normal " + std::to_string(i) + " is " +
                           std::to_string(values[i]) + ", not PyTorch's " +
                           std::to_string(std::bit_cast<float>(kSeed42First17[i])));
    }
    KINOMTL_EXPECT(
        sha256_hex(values) == "43f6127832dbda2c78ee261c51786d1ca810fb88e0e7dde517afae5cb8a504d3",
        "seed 42's 17 FP32 normals hash to their pin");
    KINOMTL_EXPECT(sha256_hex(rounded_bf16(values)) ==
                       "c30e7ec47b198c12a34ba4e7b6a142be31dd6690f2e36edfd9a56cdde89426b8",
                   "seed 42's 17 normals in BF16 hash to their pin");
    KINOMTL_EXPECT(
        stream.philox_blocks() == 5 && stream.draws() == 1 && stream.elements() == 17,
        "17 normals read 5 Philox blocks, not " + std::to_string(stream.philox_blocks()));

    kernels::NoiseStream half_stream(kernel, 42);
    const std::vector<float> halves = draw(gpu, half_stream, 17, DType::f16);
    for (std::size_t i = 0; i < halves.size(); ++i) {
        KINOMTL_EXPECT(halves[i] == static_cast<float>(static_cast<_Float16>(values[i])),
                       "F16 normal " + std::to_string(i) + " is its FP32 value rounded once");
    }

    // The fifth block's last normal falls outside a draw of 17 and is not written.
    Buffer wide = gpu.new_buffer(20 * sizeof(float), Storage::shared, Residency::activations,
                                 "noise draw and tail");
    std::ranges::fill(wide.bytes().write(), std::byte{0xff});
    kernels::NoiseStream clipped(kernel, 42);
    runtime::CommandBuffer commands = gpu.begin("noise test tail");
    clipped.normal(commands, runtime::view(wide, DType::f32, {17}));
    gpu.wait(gpu.commit(commands));
    const auto words = wide.bytes().values<std::uint32_t>();
    KINOMTL_EXPECT(words[16] == kSeed42First17[16] && words[17] == 0xffffffffu &&
                       words[18] == 0xffffffffu && words[19] == 0xffffffffu,
                   "a draw of 17 writes 17 normals and nothing after them");
}

// The order a two-stage run draws its initial noise in: stage 1's video and audio, then stage 2's
// video, all from the request seed; and one ancestral transition's video and audio from the stage-1
// stream, seed + 10000.
void check_joint_streams(runtime::Gpu& gpu, const kernels::TorchMpsNormal& kernel) {
    kernels::NoiseStream initial(kernel, 42);
    const std::array<const char*, 3> initial_pins = {
        "01958a7227c4e2bda99d65b5fe636420d9b56ad03fdae8202bfc60cd807d1482",
        "0b14a8fbe506771c5ec2575ab28393cdc855190d3e98a1d7e25016e727cce533",
        "a1069159827debefdb8510250df618fee8f15bc0e7af6a729252d66c36ae3cf9",
    };
    const std::array<std::int64_t, 3> initial_counts = {1'344 * 128, 126 * 128, 5'376 * 128};
    for (int i = 0; i < 3; ++i) {
        KINOMTL_EXPECT(
            sha256_hex(rounded_bf16(draw(gpu, initial, initial_counts[i]))) == initial_pins[i],
            "initial draw " + std::to_string(i) + " hashes to its pin");
    }
    KINOMTL_EXPECT(
        initial.draws() == 3 && initial.philox_blocks() == 219'072,
        "the three draws read 219,072 blocks, not " + std::to_string(initial.philox_blocks()));

    kernels::NoiseStream ancestral(kernel, 10'042);
    KINOMTL_EXPECT(sha256_hex(rounded_bf16(draw(gpu, ancestral, 1'344 * 128))) ==
                       "86375d4cb09208fc7e04eea9e540d8eea5ead798806fcbf8666edefa66c2d8d1",
                   "the ancestral video draw hashes to its pin");
    KINOMTL_EXPECT(sha256_hex(rounded_bf16(draw(gpu, ancestral, 126 * 128))) ==
                       "6c53d1ce034b5890b54298a01507ccf7ac253b922576e51a8ae6a5b4415f91cc",
                   "the ancestral audio draw hashes to its pin");
    KINOMTL_EXPECT(ancestral.philox_blocks() == 47'040, "the ancestral draws read 47,040 blocks");
}

// Two places the pinned draws never reach, against recorded values: seed 42's first block whose
// Box-Muller uniform falls below FP32's epsilon, block 562,686 (its first word's low 31 bits are
// 242), where the radius is sqrt(-2 log epsilon) = 5.6467; and a seed and a position above 2^32,
// whose high words the kernel takes apart from the low ones.
void check_edges(runtime::Gpu& gpu, const kernels::TorchMpsNormal& kernel) {
    const struct {
        std::uint64_t seed;
        std::uint64_t block;
        std::vector<std::uint32_t> bits;
        const char* what;
    } cases[] = {
        {42,
         562'686,
         {0xc0b42710, 0x3edf74b9, 0xbed70511, 0x3e811532},
         "the floored uniform's normals"},
        {(std::uint64_t{1} << 62) + 42,
         (std::uint64_t{1} << 33) + 3,
         {0x3f1ee9c4, 0x3ed0cf3f, 0xbf644649, 0xbf5c269c, 0x3f78e5dd, 0x3fc2879d},
         "seed 2^62 + 42's normals at block 2^33 + 3"},
    };
    for (const auto& c : cases) {
        kernels::NoiseStream stream(kernel, c.seed, c.block);
        const std::vector<float> values =
            draw(gpu, stream, static_cast<std::int64_t>(c.bits.size()));
        bool same = true;
        for (std::size_t i = 0; i < values.size(); ++i) {
            same = same && std::bit_cast<std::uint32_t>(values[i]) == c.bits[i];
        }
        KINOMTL_EXPECT(same, std::string(c.what) + " are the recorded ones, first " +
                                 std::to_string(values[0]) + " against " +
                                 std::to_string(std::bit_cast<float>(c.bits[0])));
    }
}

// A draw of 17 leaves its fifth block's last normal unread; the next draw starts at block 5.
void check_positions(runtime::Gpu& gpu, const kernels::TorchMpsNormal& kernel) {
    kernels::NoiseStream uninterrupted(kernel, 42);
    draw(gpu, uninterrupted, 17);
    const std::vector<float> expected = draw(gpu, uninterrupted, 9);

    kernels::NoiseStream resumed(kernel, 42, 5);
    KINOMTL_EXPECT(draw(gpu, resumed, 9) == expected,
                   "a stream started at block 5 draws what the uninterrupted one draws second");
    kernels::NoiseStream skipped(kernel, 42);
    skipped.advance(17);
    KINOMTL_EXPECT(skipped.philox_blocks() == 5 && skipped.draws() == 1,
                   "advancing past 17 normals counts one draw of 5 blocks");
    KINOMTL_EXPECT(draw(gpu, skipped, 9) == expected,
                   "a stream advanced past the first draw draws the second");
    skipped.advance(0);
    KINOMTL_EXPECT(skipped.draws() == 2 && skipped.philox_blocks() == 8,
                   "an empty draw reads nothing and does not count");

    Buffer integers = gpu.new_buffer(64, Storage::shared, Residency::activations, "integers");
    kernels::NoiseStream refused(kernel, 42);
    bool threw = false;
    {
        runtime::CommandBuffer commands = gpu.begin("noise test refusal");
        try {
            refused.normal(commands, runtime::view(integers, DType::i32, {16}));
        } catch (const Error&) {
            threw = true;
        }
    }
    KINOMTL_EXPECT(threw && refused.philox_blocks() == 0 && refused.draws() == 0,
                   "an I32 draw is refused and leaves the stream at its start");
    kernels::NoiseStream full(kernel, 42, std::numeric_limits<std::uint64_t>::max() - 4);
    threw = false;
    try {
        full.advance(17);
    } catch (const Error&) {
        threw = true;
    }
    KINOMTL_EXPECT(threw && full.philox_blocks() == std::numeric_limits<std::uint64_t>::max() - 4,
                   "a draw past the 64-bit position is refused");
}

using kernels::MlxKey;

// MLX's Threefry 2x32 (backend/metal/kernels/random.metal), on the CPU.
std::pair<std::uint32_t, std::uint32_t> threefry(const MlxKey& key, std::uint32_t c0,
                                                 std::uint32_t c1) {
    constexpr std::uint32_t rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
    const std::uint32_t ks[3] = {key[0], key[1], key[0] ^ key[1] ^ 0x1BD11BDAu};
    std::uint32_t x = c0 + ks[0], y = c1 + ks[1];
    for (std::uint32_t i = 0; i < 5; ++i) {
        for (const std::uint32_t r : rotations[i % 2]) {
            x += y;
            y = (y << r) | (y >> (32u - r));
            y ^= x;
        }
        x += ks[(i + 1) % 3];
        y += ks[(i + 2) % 3] + i + 1;
    }
    return {x, y};
}

// mx.random.bits of `count` 32-bit words: rows of counter pairs (j, j + rows), the first outputs
// then the second; an odd count's last pair (j, 0) and its second output dropped.
std::vector<std::uint32_t> mlx_bits(const MlxKey& key, std::uint32_t count) {
    const std::uint32_t rows = (count + 1) / 2, half = count / 2;
    std::vector<std::uint32_t> words(count);
    for (std::uint32_t j = 0; j < rows; ++j) {
        const bool last = (count & 1u) != 0 && j == half;
        const auto [x, y] = threefry(key, j, last ? 0u : j + rows);
        words[j] = x;
        if (!last) {
            words[j + rows] = y;
        }
    }
    return words;
}

// MLX's FP32 erfinv of one word's uniform on the CPU, with std::log for Metal's precise log.
float mlx_erfinv_cpu(std::uint32_t word) {
    float u = static_cast<float>(word) / 4294967296.0f;
    u = std::min(u, 0x1.fffffep-1f);
    u = 2.0f * u + (-0x1.fffffep-1f);
    float t = std::fma(u, 0.0f - u, 1.0f);
    t = std::log(t);
    float p;
    if (std::fabs(t) > 6.125f) {
        p = 3.03697567e-10f;
        for (const float c : {2.93243101e-8f, 1.22150334e-6f, 2.84108955e-5f, 3.93552968e-4f,
                              3.02698812e-3f, 4.83185798e-3f, -2.64646143e-1f, 8.40016484e-1f}) {
            p = std::fma(p, t, c);
        }
    } else {
        p = 5.43877832e-9f;
        for (const float c :
             {1.43285448e-7f, 1.22774793e-6f, 1.12963626e-7f, -5.61530760e-5f, -1.47697632e-4f,
              2.31468678e-3f, 1.15392581e-2f, -2.32015476e-1f, 8.86226892e-1f}) {
            p = std::fma(p, t, c);
        }
    }
    return u * p;
}

// MLX's normal of one word on the CPU: its erfinv in BF16, times sqrt(2) in BF16.
float mlx_normal_cpu(std::uint32_t word) {
    return round_bf16(round_bf16(mlx_erfinv_cpu(word)) * 1.4140625f);
}

// The same drawn in FP16: its erfinv in FP16, times sqrt(2), 1.4140625 in FP16 too, in FP16.
float mlx_normal_f16_cpu(std::uint32_t word) {
    const auto erfinv = static_cast<_Float16>(mlx_erfinv_cpu(word));
    return static_cast<float>(static_cast<_Float16>(static_cast<float>(erfinv) * 1.4140625f));
}

// The FP16 steps between two FP16 values of the same sign: their bit patterns' distance.
std::int64_t f16_steps(float a, float b) {
    return std::abs(
        static_cast<std::int64_t>(std::bit_cast<std::uint16_t>(static_cast<_Float16>(a))) -
        static_cast<std::int64_t>(std::bit_cast<std::uint16_t>(static_cast<_Float16>(b))));
}

// The SHA-256 of FP16 values' bits.
std::string sha256_f16_hex(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(values[i]));
    }
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest;
    CC_SHA256(bits.data(), static_cast<CC_LONG>(bits.size() * sizeof(std::uint16_t)),
              digest.data());
    std::string text;
    for (const unsigned char value : digest) {
        text += std::format("{:02x}", value);
    }
    return text;
}

// The BF16 steps between two BF16 values of the same sign: their bit patterns' distance.
std::int64_t bf16_steps(float a, float b) {
    return std::abs(static_cast<std::int64_t>(std::bit_cast<std::uint32_t>(a) >> 16) -
                    static_cast<std::int64_t>(std::bit_cast<std::uint32_t>(b) >> 16));
}

void check_mlx(runtime::Gpu& gpu) {
    const kernels::MlxNormal kernel(gpu);
    KINOMTL_EXPECT(kernels::mlx_key(0) == (MlxKey{0, 0}) &&
                       kernels::mlx_key((std::uint64_t{1} << 32) + 7) == (MlxKey{1, 7}),
                   "MLX's key of a seed: its high word, then its low");
    // MLX's tests: bits([]) of key(0) and key(1), and bits([3, 1]) of key(0).
    KINOMTL_EXPECT(mlx_bits(kernels::mlx_key(0), 1) == std::vector<std::uint32_t>{1797259609u} &&
                       mlx_bits(kernels::mlx_key(1), 1) == std::vector<std::uint32_t>{507451445u} &&
                       mlx_bits(kernels::mlx_key(0), 3) ==
                           std::vector<std::uint32_t>({4146024105u, 1351547692u, 2718843009u}),
                   "the CPU Threefry gives the words MLX's tests pin, odd counts included");
    // split(key) is bits([2, 2]): the counter pairs (0, 2) and (1, 3).
    const auto [kept, drawn] = kernels::mlx_split(kernels::mlx_key(0));
    const std::vector<std::uint32_t> four = mlx_bits(kernels::mlx_key(0), 4);
    KINOMTL_EXPECT(kept == (MlxKey{four[0], four[1]}) && drawn == (MlxKey{four[2], four[3]}) &&
                       kept[0] == 4146024105u && drawn[0] == 2718843009u,
                   "a split keeps bits [2, 2]'s first row and draws with its second");

    // A stream of seed 42: its draws, odd and even, against the CPU.
    kernels::NoiseStream stream(kernel, 42);
    MlxKey key = kernels::mlx_key(42);
    std::int64_t equal = 0, total = 0, worst = 0;
    bool bf16 = true;
    for (const std::int64_t count : {std::int64_t{17}, std::int64_t{4096}, std::int64_t{1001}}) {
        const std::vector<float> values = draw(gpu, stream, count);
        const auto [next, drawn_key] = kernels::mlx_split(key);
        key = next;
        const std::vector<std::uint32_t> words =
            mlx_bits(drawn_key, static_cast<std::uint32_t>(count));
        for (std::int64_t i = 0; i < count; ++i) {
            const float expected = mlx_normal_cpu(words[static_cast<std::size_t>(i)]);
            const float value = values[static_cast<std::size_t>(i)];
            bf16 = bf16 && round_bf16(value) == value;
            equal += value == expected;
            worst = std::max(worst, bf16_steps(value, expected));
            ++total;
        }
    }
    std::print("MLX normals: {:d} of {:d} equal to the CPU's, the rest within {:d} BF16 step\n",
               static_cast<long long>(equal), static_cast<long long>(total),
               static_cast<long long>(worst));
    KINOMTL_EXPECT(bf16 && worst <= 1 && equal * 100 >= total * 99,
                   "each MLX normal is BF16 and within one BF16 step of the CPU's, at least 99% "
                   "equal");
    KINOMTL_EXPECT(stream.draws() == 3 && stream.elements() == 17 + 4096 + 1001 &&
                       stream.philox_blocks() == 5 + 1024 + 251 &&
                       std::string(stream.backend_name()) == "mlx" &&
                       std::string(stream.profile()) == "mlx-native",
                   "the stream counts its draws and blocks and names MLX's backend");

    // F16 output: the same BF16 values; a resumed and an advanced stream continue as one does.
    kernels::NoiseStream first(kernel, 7);
    const std::vector<float> a = draw(gpu, first, 33);
    const std::vector<float> b = draw(gpu, first, 33);
    kernels::NoiseStream half(kernel, 7);
    KINOMTL_EXPECT(draw(gpu, half, 33, DType::f16) == a, "F16 holds the same values");
    kernels::NoiseStream resumed(kernel, 7, 1);
    KINOMTL_EXPECT(draw(gpu, resumed, 33) == b, "a stream resumed after a draw continues");
    kernels::NoiseStream skipped(kernel, 7);
    skipped.advance(33);
    KINOMTL_EXPECT(draw(gpu, skipped, 33) == b && skipped.draws() == 2,
                   "an advanced stream skips the draw's key");
}

// MLX v0.32.4's draws of seed 42's stream in FP16, mx.random.normal((n,), float16, key) with the
// key split before each, as the SHA-256 of their FP16 bits: 17, then 4096, then 1001 normals.
constexpr std::array<std::string_view, 3> kMlxF16Pins = {
    "ffb8a26204d2533022708bcd4e387d51e62a669e2a0cb6dcce94fb9f61b6f0c1",
    "366214aac3bc34c141c1da5a3be2fd6fc10db8e73bbdf54333113556560ea1b6",
    "d0e249478a713011ccaec1b78c4433179f2958473cca36d875a85d1c03b8ee67",
};

void check_mlx_f16(runtime::Gpu& gpu) {
    const kernels::MlxNormal kernel(gpu);
    const kernels::NormalDraw f16{.mlx_values = DType::f16};
    kernels::NoiseStream stream(kernel, 42);
    MlxKey key = kernels::mlx_key(42);
    std::int64_t equal = 0, total = 0, worst = 0;
    std::size_t pin = 0;
    for (const std::int64_t count : {std::int64_t{17}, std::int64_t{4096}, std::int64_t{1001}}) {
        const std::vector<float> values = draw(gpu, stream, count, DType::f16, f16);
        KINOMTL_EXPECT(sha256_f16_hex(values) == kMlxF16Pins[pin],
                       "seed 42's FP16 draw " + std::to_string(pin) + " is MLX's, by its pin");
        ++pin;
        const auto [next, drawn_key] = kernels::mlx_split(key);
        key = next;
        const std::vector<std::uint32_t> words =
            mlx_bits(drawn_key, static_cast<std::uint32_t>(count));
        for (std::int64_t i = 0; i < count; ++i) {
            const float expected = mlx_normal_f16_cpu(words[static_cast<std::size_t>(i)]);
            const float value = values[static_cast<std::size_t>(i)];
            equal += value == expected;
            worst = std::max(worst, f16_steps(value, expected));
            ++total;
        }
    }
    std::print(
        "MLX FP16 normals: {:d} of {:d} equal to the CPU's, the rest within {:d} FP16 "
        "step\n",
        static_cast<long long>(equal), static_cast<long long>(total),
        static_cast<long long>(worst));
    KINOMTL_EXPECT(worst <= 1 && equal * 100 >= total * 99,
                   "each FP16 normal is within one FP16 step of the CPU's, at least 99% equal");

    // F32 storage holds the same values; a BF16 draw between two FP16 draws moves the stream as
    // an FP16 one would.
    kernels::NoiseStream first(kernel, 9);
    const std::vector<float> a = draw(gpu, first, 41, DType::f16, f16);
    draw(gpu, first, 41, DType::f32);
    const std::vector<float> c = draw(gpu, first, 41, DType::f16, f16);
    kernels::NoiseStream wide(kernel, 9);
    KINOMTL_EXPECT(draw(gpu, wide, 41, DType::f32, f16) == a, "F32 holds the FP16 values");
    kernels::NoiseStream skipped(kernel, 9, 2);
    KINOMTL_EXPECT(draw(gpu, skipped, 41, DType::f16, f16) == c,
                   "a draw's type does not move the stream");
}

// The in-order draw `values` of a [channels, frames, height, width] tensor, rearranged by
// LTX's space-to-depth "c f (h q) (w r) -> (f h w) (c r q)", q = r = patch.
std::vector<float> patchified(const std::vector<float>& values, const kernels::NoisePatches& p) {
    const std::int64_t rows_h = p.height / p.patch, rows_w = p.width / p.patch;
    std::vector<float> out(values.size());
    for (std::int64_t c = 0; c < p.channels; ++c) {
        for (std::int64_t f = 0; f < p.frames; ++f) {
            for (std::int64_t h = 0; h < rows_h; ++h) {
                for (std::int64_t q = 0; q < p.patch; ++q) {
                    for (std::int64_t w = 0; w < rows_w; ++w) {
                        for (std::int64_t r = 0; r < p.patch; ++r) {
                            const std::int64_t y = h * p.patch + q, x = w * p.patch + r;
                            const std::int64_t from =
                                ((c * p.frames + f) * p.height + y) * p.width + x;
                            const std::int64_t token = (f * rows_h + h) * rows_w + w;
                            const std::int64_t channel = (c * p.patch + r) * p.patch + q;
                            out[static_cast<std::size_t>(token * p.channels * p.patch * p.patch +
                                                         channel)] =
                                values[static_cast<std::size_t>(from)];
                        }
                    }
                }
            }
        }
    }
    return out;
}

void check_patches(runtime::Gpu& gpu, const kernels::TorchMpsNormal& torch) {
    const kernels::MlxNormal mlx(gpu);
    const kernels::NoisePatches shapes[] = {{3, 2, 8, 12, 4}, {2, 3, 6, 4, 2}, {3, 1, 5, 7, 1}};
    for (const kernels::NoisePatches& p : shapes) {
        const std::int64_t count = p.channels * p.frames * p.height * p.width;
        const std::int64_t width = p.channels * p.patch * p.patch;
        const std::string label = std::to_string(p.channels) + "x" + std::to_string(p.frames) +
                                  "x" + std::to_string(p.height) + "x" + std::to_string(p.width) +
                                  " by " + std::to_string(p.patch);
        for (const bool keyed : {false, true}) {
            const auto stream = [&] {
                return keyed ? kernels::NoiseStream(mlx, 1234)
                             : kernels::NoiseStream(torch, 1234, 5);
            };
            const kernels::NormalDraw in_order{.mlx_values = DType::f16};
            const kernels::NormalDraw placed{.mlx_values = DType::f16, .patches = &p};
            kernels::NoiseStream a = stream(), b = stream();
            const std::vector<float> plain = draw(gpu, a, count, DType::f16, in_order);
            KINOMTL_EXPECT(draw(gpu, b, count, DType::f16, placed, width) == patchified(plain, p),
                           std::string(keyed ? "MLX " : "torch-mps ") + label +
                               ": a patchified draw places the in-order draw's values");
            KINOMTL_EXPECT(a.philox_blocks() == b.philox_blocks() && a.draws() == b.draws(),
                           label + ": placing a draw does not change what it consumes");
        }
    }
    Buffer storage = gpu.new_buffer(3 * 2 * 8 * 12 * 2, Storage::shared, Residency::activations,
                                    "noise patches refusal");
    const auto refused = [&](const kernels::NoisePatches& p,
                             std::initializer_list<std::int64_t> shape) {
        kernels::NoiseStream stream(torch, 1);
        runtime::CommandBuffer commands = gpu.begin("noise patches refusal");
        const kernels::NormalDraw options{.patches = &p};
        const bool threw = test::refused(
            [&] { stream.normal(commands, runtime::view(storage, DType::f16, shape), options); });
        return threw && stream.draws() == 0;
    };
    KINOMTL_EXPECT(refused({3, 2, 8, 12, 4}, {12, 47}) && refused({3, 2, 8, 12, 4}, {576}) &&
                       refused({3, 2, 6, 12, 4}, {9, 48}) && refused({3, 2, 8, 12, 0}, {12, 48}) &&
                       refused({3, 2, 6, 6, 3}, {8, 27}) && refused({0, 2, 8, 12, 4}, {0, 48}),
                   "patches that do not fit the output, a side not a multiple of the patch, a "
                   "patch that is not a power of two and an empty side are refused, consuming "
                   "nothing");
}

void check_alignment_refusals(runtime::Gpu& gpu, const kernels::TorchMpsNormal& torch) {
    const kernels::MlxNormal mlx(gpu);
    Buffer storage =
        gpu.new_buffer(64, Storage::shared, Residency::activations, "noise alignment storage");
    const auto refused = [&](auto&& encode) {
        // A refused or unexpectedly admitted draw is never submitted.
        runtime::CommandBuffer commands = gpu.begin("noise alignment refusal");
        try {
            encode(commands);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    const auto check = [&](const auto& kernel) {
        for (const DType dtype : {DType::f16, DType::f32}) {
            const std::size_t alignment = runtime::dtype_size(dtype);
            const runtime::TensorView valid = runtime::view(storage, dtype, {3}, alignment);
            const runtime::TensorView bad =
                runtime::view(storage, dtype, {3}, alignment + alignment / 2);
            kernels::NoiseStream stream(kernel, 42);
            const std::string label =
                std::string(stream.backend_name()) + " " + std::string(runtime::dtype_name(dtype));
            KINOMTL_EXPECT(refused([&](runtime::CommandBuffer& c) { stream.normal(c, bad); }),
                           label + ": a draw needs scalar alignment");
            KINOMTL_EXPECT(
                stream.draws() == 0 && stream.elements() == 0 && stream.philox_blocks() == 0,
                label + ": a refused draw does not consume the stream");
            KINOMTL_EXPECT(!refused([&](runtime::CommandBuffer& c) { stream.normal(c, valid); }),
                           label + ": scalar alignment is sufficient");
            const runtime::TensorView empty = runtime::view(storage, dtype, {0}, 1);
            KINOMTL_EXPECT(!refused([&](runtime::CommandBuffer& c) { stream.normal(c, empty); }),
                           label + ": an empty draw needs no aligned storage");
            KINOMTL_EXPECT(
                stream.draws() == 1 && stream.elements() == 3 && stream.philox_blocks() == 1,
                label + ": an empty draw leaves the position after the valid draw");
        }
    };
    check(torch);
    check(mlx);
    // Also exercise the raw encoders: the keyed stream bypasses its encoder for an empty draw.
    for (const DType dtype : {DType::f16, DType::f32}) {
        const runtime::TensorView empty = runtime::view(storage, dtype, {0}, 1);
        KINOMTL_EXPECT(!refused([&](runtime::CommandBuffer& c) { torch.encode(c, empty, 42, 0); }),
                       "an empty counter-based encode needs no aligned storage");
        KINOMTL_EXPECT(!refused([&](runtime::CommandBuffer& c) {
            mlx.encode(c, empty, kernels::mlx_key(42));
        }),
                       "an empty keyed encode needs no aligned storage");
    }
}

}  // namespace

int main() {
    return test::run("noise", [] {
        runtime::Gpu gpu;
        const kernels::TorchMpsNormal kernel(gpu);
        check_first_values(gpu, kernel);
        check_joint_streams(gpu, kernel);
        check_edges(gpu, kernel);
        check_positions(gpu, kernel);
        check_mlx(gpu);
        check_mlx_f16(gpu);
        check_patches(gpu, kernel);
        check_alignment_refusals(gpu, kernel);
    });
}
