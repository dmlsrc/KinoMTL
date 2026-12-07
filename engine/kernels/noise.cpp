#include "engine/kernels/noise.hpp"

#include <bit>
#include <limits>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/noise.h"
#include "kinomtl/error.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::kernels {

namespace {

constexpr std::uint32_t kThreadgroup = 256;

constexpr Require require("noise: ");

}  // namespace

namespace {

// MLX's threefry2x32 with 20 rounds (backend/metal/kernels/random.metal), for its key splits.
std::pair<std::uint32_t, std::uint32_t> threefry2x32(const MlxKey& key, std::uint32_t count_0,
                                                     std::uint32_t count_1) noexcept {
    constexpr std::uint32_t rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
    const std::uint32_t ks[3] = {key[0], key[1], key[0] ^ key[1] ^ 0x1BD11BDAu};
    std::uint32_t x = count_0 + ks[0];
    std::uint32_t y = count_1 + ks[1];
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

}  // namespace

MlxKey mlx_key(std::uint64_t seed) noexcept {
    return {static_cast<std::uint32_t>(seed >> 32), static_cast<std::uint32_t>(seed)};
}

// split(key) is bits([2, 2]) of the key: four words from two counter pairs, (0, 2) and (1, 3),
// words 0 and 1 the first outputs, 2 and 3 the second; the rows [0, 1] and [2, 3].
std::pair<MlxKey, MlxKey> mlx_split(const MlxKey& key) noexcept {
    const auto [w0, w2] = threefry2x32(key, 0, 2);
    const auto [w1, w3] = threefry2x32(key, 1, 3);
    return {MlxKey{w0, w1}, MlxKey{w2, w3}};
}

namespace {

using runtime::DType;

// The pipeline, of `f32` and `f16`, that writes `output`; nullptr for an empty output. Throws
// kinomtl::Error for an output that is not dense F32 or F16, one of 2^31 elements or more, past
// the kernels' 32-bit element indices, idle threads' included, or one not aligned to its scalars.
const runtime::Pipeline* normal_pipeline(const runtime::TensorView& output,
                                         const runtime::Pipeline& f32,
                                         const runtime::Pipeline& f16) {
    const runtime::Pipeline* pipeline = output.dtype == DType::f32   ? &f32
                                        : output.dtype == DType::f16 ? &f16
                                                                     : nullptr;
    require(pipeline != nullptr && output.is_dense(),
            "the output must be dense F32 or F16, not " + output.describe());
    const std::int64_t count = output.numel();
    require(count < (std::int64_t{1} << 31),
            output.describe() + " has more elements than the kernel's 32-bit indexing reaches");
    if (count == 0) {
        return nullptr;
    }
    const std::uint64_t alignment = output.dtype == DType::f32 ? 4 : 2;
    if (output.address % alignment != 0) {
        throw Error("noise: the output needs scalar alignment");
    }
    return pipeline;
}

// Where the placed kernels put `output`'s normals, as `patches` places them in the output
// [frames * height * width / patch^2, channels * patch^2] it describes. Throws kinomtl::Error for
// patches with a side that is not positive, a patch that is not a power of two, a height or width
// that is not a multiple of it, or an output of another shape.
noise::Placement placement(const runtime::TensorView& output, const NoisePatches& p) {
    const std::string shape = std::to_string(p.channels) + " x " + std::to_string(p.frames) +
                              " x " + std::to_string(p.height) + " x " + std::to_string(p.width) +
                              " by " + std::to_string(p.patch);
    require(p.channels > 0 && p.frames > 0 && p.height > 0 && p.width > 0 && p.patch > 0 &&
                (p.patch & (p.patch - 1)) == 0 && p.height % p.patch == 0 && p.width % p.patch == 0,
            "a patchified draw needs positive sides, a power-of-two patch and its height and "
            "width multiples of the patch, not " +
                shape);
    const std::int64_t rows =
        checked_product({p.frames, p.height / p.patch, p.width / p.patch}, "a draw's patch rows");
    const std::int64_t width = checked_product({p.channels, p.patch, p.patch}, "a patch's values");
    require(output.rank == 2 && output.dim(0) == rows && output.dim(1) == width,
            "a patchified draw of " + shape + " fills rows [" + std::to_string(rows) + ", " +
                std::to_string(width) + "], not " + output.describe());
    // The output holds fewer than 2^31 values (normal_pipeline), so each side fits.
    return {static_cast<std::uint32_t>(std::countr_zero(static_cast<std::uint64_t>(p.patch))),
            u32(p.channels, "the draw's channels"), u32(p.frames, "the draw's frames"),
            u32(p.height, "the draw's height"), u32(p.width, "the draw's width")};
}

runtime::Pipeline build(const runtime::Library& library, const std::string& function, bool placed) {
    const runtime::FunctionConstant constants[] = {{noise::kPlacedConstant, placed ? 1u : 0u}};
    return library.pipeline(function, constants);
}

}  // namespace

MlxNormal::MlxNormal(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("noise");
    for (const bool placed : {false, true}) {
        for (const bool f16_values : {false, true}) {
            for (const bool f16_storage : {false, true}) {
                pipelines_.at(placed).at(f16_values).at(f16_storage) =
                    build(library,
                          std::string("kinomtl_mlx_normal_") + (f16_values ? "f16_" : "bf16_") +
                              (f16_storage ? "f16" : "f32"),
                          placed);
            }
        }
    }
}

void MlxNormal::encode(runtime::CommandBuffer& commands, const runtime::TensorView& output,
                       const MlxKey& key, DType values, const NoisePatches* patches) const {
    require(
        values == DType::bf16 || values == DType::f16,
        std::string("MLX's normals are drawn in BF16 or F16, not ") + runtime::dtype_name(values));
    const bool placed = patches != nullptr;
    const auto& by_storage = pipelines_.at(placed).at(values == DType::f16);
    const runtime::Pipeline* pipeline = normal_pipeline(output, by_storage[0], by_storage[1]);
    const noise::Placement place = placed ? placement(output, *patches) : noise::Placement{};
    if (pipeline == nullptr) {
        return;
    }
    const auto words = static_cast<std::uint32_t>(output.numel());
    const noise::MlxParams params{key[0], key[1], words, (words + 1) / 2};
    commands.bind(noise::kMlxOutput, output.address);
    commands.bind_constant(noise::kMlxParams, params);
    commands.bind_constant(noise::kMlxPlacement, place);
    commands.barrier();
    const std::uint32_t threads = placed ? groups(words, noise::kMlxPlacedPerThread) : words;
    commands.dispatch(*pipeline, {groups(threads, kThreadgroup), 1, 1}, {kThreadgroup, 1, 1});
}

TorchMpsNormal::TorchMpsNormal(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("noise");
    f32_ = build(library, "kinomtl_torch_mps_normal_f32", false);
    f16_ = build(library, "kinomtl_torch_mps_normal_f16", false);
    placed_f32_ = build(library, "kinomtl_torch_mps_normal_f32", true);
    placed_f16_ = build(library, "kinomtl_torch_mps_normal_f16", true);
}

void TorchMpsNormal::encode(runtime::CommandBuffer& commands, const runtime::TensorView& output,
                            std::uint64_t seed, std::uint64_t offset,
                            const NoisePatches* patches) const {
    const bool placed = patches != nullptr;
    const runtime::Pipeline* pipeline =
        normal_pipeline(output, placed ? placed_f32_ : f32_, placed ? placed_f16_ : f16_);
    const noise::Placement place = placed ? placement(output, *patches) : noise::Placement{};
    if (pipeline == nullptr) {
        return;
    }
    const std::int64_t count = output.numel();
    const noise::NormalParams params{
        static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32),
        static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(offset >> 32),
        static_cast<std::uint32_t>(count)};
    const auto blocks = static_cast<std::uint32_t>(noise_blocks(count));
    commands.bind(noise::kNormalOutput, output.address);
    commands.bind_constant(noise::kNormalParams, params);
    commands.bind_constant(noise::kNormalPlacement, place);
    commands.barrier();
    commands.dispatch(*pipeline, {groups(blocks, kThreadgroup), 1, 1}, {kThreadgroup, 1, 1});
}

std::uint64_t noise_blocks(std::int64_t elements) noexcept {
    return (static_cast<std::uint64_t>(elements) + noise::kBlockWidth - 1) / noise::kBlockWidth;
}

NoiseStream::NoiseStream(const TorchMpsNormal& kernel, std::uint64_t seed,
                         std::uint64_t philox_blocks, std::int64_t draws, std::int64_t elements)
    : torch_(&kernel),
      seed_(seed),
      philox_blocks_(philox_blocks),
      draws_(draws),
      elements_(elements) {
    require(draws >= 0 && elements >= 0, "a stream's position cannot be negative");
}

NoiseStream::NoiseStream(const MlxNormal& kernel, std::uint64_t seed, std::int64_t draws,
                         std::uint64_t philox_blocks, std::int64_t elements)
    : mlx_(&kernel),
      key_(mlx_key(seed)),
      seed_(seed),
      philox_blocks_(philox_blocks),
      draws_(draws),
      elements_(elements) {
    require(draws >= 0 && elements >= 0, "a stream's position cannot be negative");
    for (std::int64_t d = 0; d < draws; ++d) {
        key_ = mlx_split(key_).first;
    }
}

const char* NoiseStream::backend_name() const noexcept {
    return mlx_ != nullptr ? kMlxBackend : kTorchMpsBackend;
}

const char* NoiseStream::profile() const noexcept {
    return mlx_ != nullptr ? kMlxProfile : kTorchMpsProfile;
}

void NoiseStream::normal(runtime::CommandBuffer& commands, const runtime::TensorView& output,
                         const NormalDraw& draw) {
    const std::int64_t elements = output.numel();
    check_room(elements);
    // encode() throws before encoding anything, so a refused draw leaves the stream where it was.
    if (mlx_ != nullptr) {
        // An empty draw makes nothing and leaves the key.
        if (elements > 0) {
            const auto [kept, drawn] = mlx_split(key_);
            mlx_->encode(commands, output, drawn, draw.mlx_values, draw.patches);
            key_ = kept;
        }
    } else {
        torch_->encode(commands, output, seed_, philox_blocks_, draw.patches);
    }
    consume(elements);
}

void NoiseStream::advance(std::int64_t elements) {
    require(elements >= 0, "a draw cannot have " + std::to_string(elements) + " elements");
    check_room(elements);
    if (mlx_ != nullptr && elements > 0) {
        key_ = mlx_split(key_).first;
    }
    consume(elements);
}

// The position after a draw must stay below 2^64.
void NoiseStream::check_room(std::int64_t elements) const {
    require(noise_blocks(elements) <= std::numeric_limits<std::uint64_t>::max() - philox_blocks_,
            "the stream exhausted its unsigned 64-bit Philox position");
}

// An empty draw reads no block and does not count.
void NoiseStream::consume(std::int64_t elements) noexcept {
    if (elements == 0) {
        return;
    }
    philox_blocks_ += noise_blocks(elements);
    draws_ += 1;
    elements_ += elements;
}

}  // namespace kinomtl::kernels
