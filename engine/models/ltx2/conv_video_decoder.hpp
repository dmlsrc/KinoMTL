// LTX's conv video decoder: normalized latents to RGB frames, on the Winograd convolution and LTX's
// VAE kernels. LTX-2.3 and LTX-2.5 share it byte for byte; only the checkpoint's key prefix
// differs.
//
// Each temporal tile runs as a fixed sequence of layers over two activation slots sized for the
// largest tile: the residual stream in one, a residual block's inner activation or an upsample's
// output in the other. PixelNorm and SiLU are applied by the next convolution, band by band into
// its scratch just before each band's transform; depth-to-space and unpatchify happen inside the
// previous convolution's store, and residuals are added in place, so no layer writes a tensor of
// the activation's size for them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/models/ltx2/video_decoding.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::ltx2 {

// One block of the decoder, in the order the checkpoint's config lists them; the decoder runs
// them last to first.
struct ConvDecoderBlock {
    enum class Kind { res, compress_space, compress_time, compress_all };
    Kind kind;
    // A res block's residual blocks, or the factor a compress block divides channels by.
    int count;
};

struct ConvDecoderConfig {
    int latent_channels = 128;
    int base_channels = 128;
    int out_channels = 3;
    int patch_size = 4;
    std::vector<ConvDecoderBlock> blocks;

    // LTX-2.3's conv video VAE decoder, which LTX-2.5 shares.
    static ConvDecoderConfig ltx();

    // Channels after conv_in: the base width times every compress block's divisor.
    int bottleneck_channels() const;
    // Decoded frames per latent frame after the first, and pixels per latent pixel.
    int time_scale() const;
    int space_scale() const;
};

// The conv decoder's temporal tiling: tiles of `tile_frames` decoded frames overlapping by
// `overlap_frames`, both multiples of `time_scale`, each after the first starting one latent frame
// early for context, with weights that ramp linearly across each overlap. A latent that decodes to
// at most `tile_frames` frames, or tile_frames 0, is one tile. Throws kinomtl::Error for a plan in
// which a frame lies in more than two tiles, which happens only when the overlap is long against
// the tile.
std::vector<TemporalTile> plan_temporal_tiles(std::int64_t latent_frames, int time_scale,
                                              std::int64_t tile_frames,
                                              std::int64_t overlap_frames);

class ConvVideoDecoder {
   public:
    using Options = VideoDecodeOptions;

    // Bytes the decoder holds, and the last decode's plan, for reports.
    struct Memory {
        std::size_t mapped = 0;       // the checkpoint pages holding the decoder's tensors
        std::size_t filters = 0;      // resident transformed filters
        std::size_t activations = 0;  // the two slots
        std::size_t scratch = 0;      // Winograd bands, the transient filter slab, normalized rows
        std::size_t frames = 0;       // the tail of the previous tile and its blend
        std::size_t budget = 0;       // what the plan had for the decode's buffers
        std::size_t tiles = 0;
        std::int64_t tile_frames = 0;  // the plan's tile length, as Options::tile_frames; 0: one
    };

    // Binds the decoder's tensors in `checkpoint`, a full LTX checkpoint (keys under "vae.") or a
    // conv VAE file (keys without a prefix), mapping only their pages, and transforms the
    // filters of every layer that keeps them. Throws kinomtl::Error, before any GPU work, for a
    // missing, unexpected or misshapen tensor.
    ConvVideoDecoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& checkpoint,
                     const ConvDecoderConfig& config, const Options& options);
    ~ConvVideoDecoder();

    const ConvDecoderConfig& config() const noexcept { return config_; }
    const Options& options() const noexcept { return options_; }

    // The tile length a latent of this shape decodes in when its buffers may take `budget`
    // bytes: Options::tile_frames when set; otherwise 0 (one tile) when the whole latent fits, or
    // the longest length that fits. Throws kinomtl::Error when no tile fits.
    std::int64_t tile_frames_for(std::int64_t latent_frames, std::int64_t latent_height,
                                 std::int64_t latent_width, std::size_t budget) const;
    // The tiles of that length.
    std::vector<TemporalTile> plan(std::int64_t latent_frames, std::int64_t latent_height,
                                   std::int64_t latent_width, std::size_t budget) const;
    // The bytes a decode's buffers take for these tiles of a latent of this spatial size.
    std::size_t buffer_bytes(const std::vector<TemporalTile>& tiles, std::int64_t latent_height,
                             std::int64_t latent_width) const;
    // The budget decode() plans with: Options::memory_budget, or what the system has now
    // (decode_memory_budget).
    std::size_t memory_budget() const;

    // Decodes `latent`, normalized [C, F, H, W] in F32, BF16 or F16 on the GPU, dense or a
    // token-major latent seen channels first (channels_first_view), handing the finished
    // frames to `sink` in order. Throws kinomtl::Error for a latent of the wrong channels, and if
    // a decoded frame is not finite.
    void decode(const runtime::TensorView& latent, FrameSink& sink);

    // What the last decode held, allocated for its largest tile.
    const Memory& memory() const noexcept { return memory_; }

   private:
    struct Layers;
    struct Needs;
    Needs needs(const std::vector<TemporalTile>& tiles, std::int64_t latent_height,
                std::int64_t latent_width) const;

    runtime::Gpu& gpu_;
    ConvDecoderConfig config_;
    Options options_;
    std::unique_ptr<VaeKernels> kernels_;
    std::unique_ptr<kernels::FiniteCheck> finite_;  // a tile's decoded frames
    std::unique_ptr<runtime::FileWindows> windows_;
    std::unique_ptr<Layers> layers_;
    runtime::Buffer statistics_;  // F32 [2, latent channels]: std, then mean
    Memory memory_;
};

}  // namespace kinomtl::ltx2
