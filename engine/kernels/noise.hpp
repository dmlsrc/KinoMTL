// Normal noise, two streams (noise.metal): torch-mps, which reproduces PyTorch 2.13.0's MPS
// `normal` stream bit for bit; and MLX's keyed stream, mx.random.normal in BF16 or FP16 as MLX
// v0.32.4 draws it, bit for bit.
//
// A torch-mps stream is a seed and a position counted in Philox blocks of four normals. Each draw
// of n normals reads the next ceil(n / 4) blocks, so a draw's last block is never shared with the
// next draw, as PyTorch offsets its MPS generator. An MLX stream is a key, MLX's key of the seed,
// split before each draw: the draw takes the second half, and the stream keeps the first. Both
// count their position in Philox blocks too.
#pragma once

#include <array>
#include <cstdint>
#include <utility>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::kernels {

// A draw shaped as a [channels, frames, height, width] tensor, its normals in that element
// order, stored patchified by `patch`: element (c, f, y, x) in row
// (f * height / patch + y / patch) * width / patch + x / patch of an output
// [frames * height * width / patch^2, channels * patch^2], channel
// c * patch^2 + (x % patch) * patch + y % patch. That is LTX's space-to-depth order, in which the
// diffusion decoder takes its pixel noise.
struct NoisePatches {
    std::int64_t channels = 0;
    std::int64_t frames = 0;
    std::int64_t height = 0;  // a multiple of patch
    std::int64_t width = 0;   // a multiple of patch
    std::int64_t patch = 0;   // a power of two
};

// The kernel, its pipelines built once before any timed work.
class TorchMpsNormal {
   public:
    explicit TorchMpsNormal(runtime::Gpu& gpu);

    // Encodes `output.numel()` normals from Philox blocks offset, offset + 1, ... of the stream
    // `seed` into `output`, dense F32, or F16 (each rounded once from FP32) as KinoMTL's latents
    // are, in order or placed as `patches` says. Throws kinomtl::Error, before encoding anything,
    // for any other output, one of 2^31 or more elements, or patches it does not match.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& output,
                std::uint64_t seed, std::uint64_t offset,
                const NoisePatches* patches = nullptr) const;

   private:
    runtime::Pipeline f32_;
    runtime::Pipeline f16_;
    runtime::Pipeline placed_f32_;
    runtime::Pipeline placed_f16_;
};

// MLX's key: two words, mx.random.key(seed) = (seed >> 32, seed & 0xffffffff).
using MlxKey = std::array<std::uint32_t, 2>;
MlxKey mlx_key(std::uint64_t seed) noexcept;
// mx.random.split(key): the key the stream keeps, then the one a draw takes.
std::pair<MlxKey, MlxKey> mlx_split(const MlxKey& key) noexcept;

// MLX's normal kernel, its pipelines built once before any timed work.
class MlxNormal {
   public:
    explicit MlxNormal(runtime::Gpu& gpu);

    // Encodes `output.numel()` normals of `key`, as mx.random.normal(shape, values, key) draws
    // them in `values`, BF16 or F16, into `output`, dense F32 or F16, in order or placed as
    // `patches` says. Throws kinomtl::Error, before encoding anything, for any other output or
    // type, one of 2^31 or more elements, or patches it does not match.
    void encode(runtime::CommandBuffer& commands, const runtime::TensorView& output,
                const MlxKey& key, runtime::DType values = runtime::DType::bf16,
                const NoisePatches* patches = nullptr) const;

   private:
    // By placement, then values (BF16, F16), then storage (F32, F16).
    std::array<std::array<std::array<runtime::Pipeline, 2>, 2>, 2> pipelines_;
};

// What a stream's next draw takes beyond its output.
struct NormalDraw {
    // The type an MLX stream draws its values in: BF16, as generation draws its latents' noise,
    // or F16, as the diffusion decoder draws its pixel noise. A torch-mps stream draws FP32 and
    // rounds each value once to the output's type, whatever this says.
    runtime::DType mlx_values = runtime::DType::bf16;
    // The draw's shape and its patchified place in the output, or none for normals in order.
    const NoisePatches* patches = nullptr;
};

// Philox blocks a draw of `elements` normals reads.
std::uint64_t noise_blocks(std::int64_t elements) noexcept;

// One ordered stream of normal draws: the seed, and how far its draws have read.
class NoiseStream {
   public:
    // A torch-mps stream of `seed` at `philox_blocks`, 0 for its start, past `draws` draws of
    // `elements` normals in all: the blocks place it, the counts follow it.
    NoiseStream(const TorchMpsNormal& kernel, std::uint64_t seed, std::uint64_t philox_blocks = 0,
                std::int64_t draws = 0, std::int64_t elements = 0);
    // An MLX stream of `seed`, past `draws` draws: its key split once for each, its position
    // counted from `philox_blocks` and `elements`.
    NoiseStream(const MlxNormal& kernel, std::uint64_t seed, std::int64_t draws = 0,
                std::uint64_t philox_blocks = 0, std::int64_t elements = 0);

    // Encodes the next draw into `output` (TorchMpsNormal::encode or MlxNormal::encode) as `draw`
    // says and moves past it. Throws kinomtl::Error when the stream's 64-bit position would
    // overflow.
    void normal(runtime::CommandBuffer& commands, const runtime::TensorView& output,
                const NormalDraw& draw = {});
    // Moves past a draw of `elements` normals without making it, as a restart skips draws it
    // already holds.
    void advance(std::int64_t elements);

    NoiseBackend backend() const noexcept {
        return mlx_ != nullptr ? NoiseBackend::mlx : NoiseBackend::torch_mps;
    }
    // kTorchMpsBackend or kMlxBackend, and its profile.
    const char* backend_name() const noexcept;
    const char* profile() const noexcept;
    std::uint64_t seed() const noexcept { return seed_; }
    std::uint64_t philox_blocks() const noexcept { return philox_blocks_; }
    std::int64_t draws() const noexcept { return draws_; }
    std::int64_t elements() const noexcept { return elements_; }

   private:
    void check_room(std::int64_t elements) const;
    void consume(std::int64_t elements) noexcept;

    const TorchMpsNormal* torch_ = nullptr;
    const MlxNormal* mlx_ = nullptr;
    MlxKey key_{};
    std::uint64_t seed_;
    std::uint64_t philox_blocks_;
    std::int64_t draws_ = 0;
    std::int64_t elements_ = 0;
};

}  // namespace kinomtl::kernels
