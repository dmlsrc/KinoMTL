// LTX-2.5's diffusion video decoder: normalized latents to RGB frames in one x0 step of a
// conditional model over pixel noise. LTX-2.3's latents decode with it too: both generations share
// the encoder and the latent statistics.
//
// Four stages of deterministic neighborhood-attention blocks, each followed by a linear pixel
// shuffle, turn the latent into the final stage's context; the final stage's blocks, modulated by
// the timestep t = 1 and conditioned on that context, turn 4x4-patchified pixel noise into the
// frames. Every block is a weighted RMSNorm, the queries and keys with their per-head norms and
// 3-D rotary embedding, exact 3-D neighborhood attention and its output projection, then a
// weighted RMSNorm and a SwiGLU; the final stage's norms are modulated and its blocks first add
// the context's projection.
//
// The residual stream is updated in place by the products that add into it (the attention's
// output projection, the SwiGLU's down product and the context projection), the attention writes
// its output over its queries, and the pixel shuffles and the final unpatchify are written by
// their products' stores. A decode allocates one set of buffers, sized for its largest stage and
// tile, and reuses it for every block, stage and tile.
//
// Stages 1 to 3 run once over the whole latent and their output stays resident; stage 4 and the
// final stage run per tile, temporal tiles first and spatial ones only when no temporal plan fits,
// blended linearly over their overlaps and handed out as they finish. Each tile draws its own
// noise from one stream at the request's seed.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/video_decoding.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::ltx2 {

// Extents along frames, rows and columns: a window or a stride.
using Extents = std::array<std::int64_t, 3>;

// The decoder's shape, from the checkpoint's config metadata and its tensors.
struct DiffusionDecoderConfig {
    struct Upsample {
        Extents stride;  // frames, rows, columns
        int reduction;   // the channels' divisor
    };
    int latent_channels = 128;
    int out_channels = 3;
    int patch_size = 4;
    int head_dim = 64;
    // The deterministic stages' widths, block counts and windows, then the final stage's.
    std::vector<int> stage_channels;
    std::vector<int> stage_depths;
    std::vector<Extents> stage_windows;
    std::vector<Upsample> upsamples;  // one after each deterministic stage
    int timestep_embedding = 384;
    double timestep_multiplier = 1000.0;

    // The checkpoint's: the file's config metadata where it has one, the reference's values for
    // the fields it leaves out (one step, x0, a multiplier of 1000, an embedding of 384), each
    // width checked against the tensors under `prefix`. Throws kinomtl::Error for a config this
    // decoder does not run: more than one step, a v output, another resampler or padding, or
    // widths the tensors do not have.
    static DiffusionDecoderConfig from_file(const runtime::SafetensorsFile& file,
                                            const std::string& prefix);

    std::size_t deterministic_stages() const noexcept { return upsamples.size(); }
    // The final stage's width, heads and window.
    int final_channels() const { return stage_channels.back(); }
    // A stage's SwiGLU hidden width: four times its width, rounded up to 16.
    int hidden(std::size_t stage) const;
    // Decoded frames per latent frame after the first, and pixels per latent pixel: 8 and 32.
    int time_scale() const;
    int space_scale() const;
    // The smallest latent the windows fit: 3 x 7 x 7 for LTX-2.5's file.
    Extents minimum_latent() const;
    // Latent frames repeated after the last before stage 1, as the reference's border workaround
    // pads them: 2.
    int ghost_frames() const;
};

// A plan's tiles: decoded frames per temporal tile and their overlap, and pixels per side of a
// spatial tile and their overlap; 0 frames or pixels for none.
struct DiffusionTilePlan {
    std::int64_t tile_frames = 0;
    std::int64_t overlap_frames = 0;
    std::int64_t tile_pixels = 0;
    std::int64_t overlap_pixels = 0;

    bool one_pass() const noexcept { return tile_frames == 0 && tile_pixels == 0; }
    bool operator==(const DiffusionTilePlan&) const = default;
};

// [start, end) intervals of `length` cells: starts every `stride`, each `tile` long, a last one
// shorter than `min_size` merged into the one before, the last running to the end; one interval
// when the length is at most a tile.
std::vector<std::array<std::int64_t, 2>> tile_intervals(std::int64_t length, std::int64_t tile,
                                                        std::int64_t stride, std::int64_t min_size);

// Temporal tile lengths, multiples of 8 decoded frames, that cut `stage4_frames` final-stage
// context frames into 2, 3, 4, ... tiles, the shortest length for each count, fewest tiles first:
// for 721 decoded frames 384, 264, 208, 168, 144, 128, ...
std::vector<std::int64_t> equalized_temporal_tiles(std::int64_t stage4_frames);

class DiffusionVideoDecoder {
   public:
    struct Options {
        // The temporal tiles: Options::tile_frames unset plans automatically, 0 decodes in one
        // pass, and a length decodes in temporal tiles of it overlapping by overlap_frames. The
        // memory budget bounds an automatic plan.
        VideoDecodeOptions tiles;
        DiffusionDecodeOptions sharpening;
        std::uint64_t seed = 42;
        NoiseBackend noise = NoiseBackend::mlx;
    };

    // Bytes the decoder holds, and the last decode's plan, for reports.
    struct Memory {
        std::size_t weights = 0;   // the products' weights and the small tensors
        std::size_t buffers = 0;   // the last decode's buffers, allocated for its largest tile
        std::size_t features = 0;  // of which the resident output of stages 1 to 3
        std::size_t budget = 0;    // what an automatic plan had for its buffers
        std::size_t tiles = 0;
        // The plan, and its tiles along time, rows and columns.
        DiffusionTilePlan plan;
        std::size_t temporal_tiles = 0, row_tiles = 0, column_tiles = 0;
    };

    // Where the decode's noise stream stopped: after `draws` draws of `elements` normals, at
    // `philox_blocks`.
    struct NoiseState {
        NoiseBackend backend = NoiseBackend::mlx;
        std::uint64_t seed = 0;
        std::int64_t draws = 0;
        std::int64_t elements = 0;
        std::uint64_t philox_blocks = 0;
    };

    // Binds the decoder in `file` (an LTX-2.5 diffusion VAE file, its decoder under "decoder.",
    // "vae.decoder." or "vae_decoder."): every tensor it consumes at its exact shape, BF16, F16 or
    // F32, converted to FP16; static gates, where the file has them, applied in the products that
    // they scale; type_emb and tensors past the decoder's ignored. Throws kinomtl::Error, before
    // any GPU work, for a file without such a decoder, a config it does not run, or a missing or
    // misshapen tensor.
    DiffusionVideoDecoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                          const Options& options);
    ~DiffusionVideoDecoder();
    DiffusionVideoDecoder(const DiffusionVideoDecoder&) = delete;
    DiffusionVideoDecoder& operator=(const DiffusionVideoDecoder&) = delete;

    const DiffusionDecoderConfig& config() const noexcept { return config_; }
    const Options& options() const noexcept { return options_; }

    // The plan a latent of these frames, rows and columns decodes with when its buffers may take
    // `budget` bytes: one pass when Options::tiles.tile_frames is 0, its temporal tiles when it is
    // a length; otherwise one pass when it fits, then the temporal tiles of at least 64 frames
    // that compute the fewest tokens, then shorter ones, then spatial tiles. Throws
    // kinomtl::Error for a requested plan the kernels or the device cannot address, or when no
    // plan fits the budget.
    DiffusionTilePlan plan(std::int64_t latent_frames, std::int64_t latent_height,
                           std::int64_t latent_width, std::size_t budget) const;
    // The bytes a decode's buffers take under `plan`, and whether the kernels and the device
    // address its buffers and volumes.
    std::size_t buffer_bytes(std::int64_t latent_frames, std::int64_t latent_height,
                             std::int64_t latent_width, const DiffusionTilePlan& plan) const;
    bool addressable(std::int64_t latent_frames, std::int64_t latent_height,
                     std::int64_t latent_width, const DiffusionTilePlan& plan) const;
    // The budget an automatic plan has: Options::tiles.memory_budget, or what the system has now
    // (decode_memory_budget).
    std::size_t memory_budget() const;

    // Decodes `latent`, normalized [C, F, H, W] in F32, BF16 or F16 on the GPU, dense or a
    // token-major latent seen channels first (channels_first_view), handing the finished frames,
    // F16 [n, 32 H, 32 W, 3] on the [-1, 1] scale, unclamped, to `sink` in order: 1 + 8 (F - 1)
    // frames in all. `plan`, when given, replaces the plan the options choose. A replay attempt
    // can pass its already sampled budget, so this decode uses the same budget if it replans.
    // Throws kinomtl::Error for a latent of the wrong channels, a plan it cannot run, or a tile
    // whose frames are not finite.
    void decode(const runtime::TensorView& latent, FrameSink& sink,
                const DiffusionTilePlan* plan = nullptr,
                std::optional<std::size_t> sampled_budget = std::nullopt);

    // Jobs that build the pipelines a decode of a latent of these frames, rows and columns runs
    // that construction could not, its attentions' for the grids the plan gives (`plan`, or the
    // one decode() would choose): for runtime::run_concurrently on any thread, ahead of the
    // decode, which otherwise builds them itself before its first dispatch. They read this
    // decoder, which must outlive them.
    std::vector<std::function<void()>> pipeline_builds(
        std::int64_t latent_frames, std::int64_t latent_height, std::int64_t latent_width,
        const DiffusionTilePlan* plan = nullptr) const;

    // Jobs that build every product and Q/K pipeline the decoder in `file` builds as it is made,
    // on `products`, from the file's configuration alone: for a runtime::PipelineBatch started
    // before the decoder is made, on any family, so that its own builds find them compiled.
    // Throws kinomtl::Error, as the constructor does, for a file without the decoder.
    static std::vector<std::function<void()>> pipeline_builds(
        runtime::Gpu& gpu, const kernels::ProductKernels& products,
        const runtime::SafetensorsFile& file);

    // What the last decode held, and where its noise stream stopped.
    const Memory& memory() const noexcept { return memory_; }
    const NoiseState& noise_state() const noexcept { return noise_state_; }

   private:
    struct Parts;
    struct Geometry;
    struct Needs;
    Geometry geometry(std::int64_t latent_frames, std::int64_t latent_height,
                      std::int64_t latent_width) const;
    Needs needs(const Geometry& geometry, const DiffusionTilePlan& plan) const;
    std::vector<std::function<void()>> attention_builds(const Geometry& geometry,
                                                        const Needs& need) const;
    // The construction's product and Q/K builds for the decoder of configuration `config` under
    // `prefix` in `file`, its Q/K pipelines through `qk`, by width.
    static std::vector<std::function<void()>> builds_for(
        const kernels::ProductKernels& products, const runtime::SafetensorsFile& file,
        const std::string& prefix, const DiffusionDecoderConfig& config,
        const std::function<void(std::int64_t width)>& qk);

    runtime::Gpu& gpu_;
    DiffusionDecoderConfig config_;
    Options options_;
    std::unique_ptr<Parts> parts_;
    Memory memory_;
    NoiseState noise_state_;
};

}  // namespace kinomtl::ltx2
