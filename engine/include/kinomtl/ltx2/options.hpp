// How LTX's components compute, as a run chooses: the products the transformer runs through
// rank-26 block products, its sparse video self-attention, the video decoder, the conv video
// decoder's tiles, memory and filters, and the diffusion decoder's sharpening; and what an HDR
// run's EXRs hold.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace kinomtl::ltx2 {

// The stage-boundary previews selected by --decode-intermediates.
enum class IntermediateDecode : std::uint8_t { off, video, frames, both };

// What an HDR run's EXR images and EXR frames hold, as --hdr names it: SRGB_LINEAR, linear
// Rec.709 light; ACESCG, linear ACEScg light; ACESCCT, ACEScct codes.
enum class HdrAuthoring : std::uint8_t { srgb_linear, acescg, acescct };
// `authoring` as --hdr names it: SRGB_LINEAR, ACESCG or ACESCCT.
std::string_view hdr_authoring_name(HdrAuthoring authoring) noexcept;

// How a reference video's frames fit a stage: pad, inside the stage without upscaling and padded
// below and to the right; crop, cover-resized and center-cropped as an image is.
enum class ReferenceFit : std::uint8_t { pad, crop };

// The spatial filter used when an SDR reference clip needs resizing.
enum class ReferenceFilter : std::uint8_t { bilinear, lanczos };

constexpr std::string_view reference_filter_name(ReferenceFilter filter) noexcept {
    return filter == ReferenceFilter::lanczos ? "lanczos" : "bilinear";
}

// The products a Transformer runs through rank-26 block products, as `--rank26` names them: off,
// feed-forward, projections or all.
struct Rank26Products {
    bool feed_forward = true;
    bool projections = false;

    std::string_view name() const noexcept;
    // The products `name` names, or nullopt for any other name.
    static std::optional<Rank26Products> parse(std::string_view name) noexcept;
};

// The refinements every sparse step applies, as `--sparse-attention-refinement` names them:
// off, routing (error-ranked routing), first-order (the first-order term) or all.
struct SparseRefinement {
    bool error_routing = true;
    bool first_order = false;

    std::string_view name() const noexcept;
    // The refinements `name` names, or nullopt for any other name.
    static std::optional<SparseRefinement> parse(std::string_view name) noexcept;
    bool operator==(const SparseRefinement&) const = default;
};

// One denoising stage's sparse video self-attention, Sol-Attn, resolved against its steps: each
// step's tau, or nullopt for a dense step; the transformer blocks that stay dense on its sparse
// steps, ascending; and the refinements its sparse steps apply.
struct StageSparseAttention {
    std::vector<std::optional<double>> taus;
    std::vector<std::int64_t> dense_layers;
    SparseRefinement refinement;

    // Whether a step of the stage is sparse.
    bool active() const noexcept;
    bool operator==(const StageSparseAttention&) const = default;
};

// How a chunked run decodes its stitched video latent, as --chunk-decode names it: chunks, each
// chunk's latents decoded on their own and joined where they overlap, the seams crossfaded, as the
// Lightricks reference decodes; whole, the stitched latent decoded as one clip.
enum class ChunkDecode : std::uint8_t { chunks, whole };

// `decode` as --chunk-decode names it: "chunks" or "whole".
std::string_view chunk_decode_name(ChunkDecode decode) noexcept;

// What a chunked run's stage 2 does with each later chunk's exposure, as --chunk-exposure resolves
// it (models/ltx2/chunk_exposure.hpp): keep, each new latent frame shifted channel by channel so
// that the refine moves its mean as much as it moved the frames the chunk carries in, where a
// refine beside held frames brightens them; off, the new frames as the refine leaves them.
enum class ChunkExposure : std::uint8_t { keep, off };

// `exposure` as --chunk-exposure names it: "keep" or "off".
std::string_view chunk_exposure_name(ChunkExposure exposure) noexcept;

// The decoder that turns a run's video latents into frames, as --video-vae names it: conv, the
// convolutional decoder of LTX-2.3's checkpoint and LTX-2.5's conv VAE file; diffusion, LTX-2.5's
// one-step diffusion decoder, whose file decodes either generation's latents.
enum class VideoDecoderKind : std::uint8_t { conv, diffusion };
// `decoder` as --video-vae names it: "conv" or "diffusion".
std::string_view video_decoder_name(VideoDecoderKind decoder) noexcept;

// The conv VAE layers that keep their Winograd-transformed input in FP32
// (WinogradConv3d::Options::fp32_transform), for measurements: none, the output convolution, or
// all. Activations, weights and transformed filters stay FP16 either way.
enum class Fp32Transforms { none, output, all };

// How the conv video decoder decodes: its temporal tiles, its memory, and its filters.
struct VideoDecodeOptions {
    // Decoded frames per temporal tile, and their overlap. Without tile_frames the decoder takes
    // the longest tile whose buffers fit the memory budget, one tile when the whole latent fits:
    // longer tiles recompute fewer overlapping frames and are faster. 0 decodes the whole latent
    // as one tile.
    std::optional<std::int64_t> tile_frames;
    std::int64_t overlap_frames = 8;
    // The bytes a decode's buffers may take. Without it: the memory the system can still give
    // without swapping, less 4 GiB, and no more than the GPU's recommended working set leaves.
    std::optional<std::size_t> memory_budget;
    // The most bytes a Winograd band's transformed input, and its product, each take; a
    // band is at least one tile row however large that is.
    std::size_t band_budget = std::size_t{128} << 20;
    // Keep every layer's transformed filters. By default, layers whose filters would take
    // 400 MB or more (the 1024-channel residual blocks and the two widest upsamplers) transform
    // them per call, in slabs of 512 output channels.
    bool resident_filters = false;
    // The layers that keep their Winograd-transformed input in FP32.
    Fp32Transforms fp32_transforms = Fp32Transforms::none;
};

// A diffusion decode's tiles, as its report records them (GenerateReport::DiffusionDecode): decoded
// frames per temporal tile and their overlap, and pixels per side of a spatial tile and theirs; 0
// for none, all 0 for one pass.
struct DiffusionTiles {
    std::int64_t tile_frames = 0;
    std::int64_t overlap_frames = 0;
    std::int64_t tile_pixels = 0;
    std::int64_t overlap_pixels = 0;

    bool operator==(const DiffusionTiles&) const = default;
};

// What the diffusion video decoder takes beyond the tiles both decoders share: the unsharp mask of
// its final stage's context, as --vae-sharpen and --vae-sharpen-radius set it, and the tiles a
// decode restart replays. Its noise comes from the run's seed and noise stream.
struct DiffusionDecodeOptions {
    // The mask's amount, 0 to 10: context + amount * (context - blur(context)). 0 leaves the
    // context as decoded.
    double sharpen = 0.0;
    // The blur's radius in output pixels, above 0 and at most 8; the Gaussian's standard deviation
    // is a quarter of it in context cells.
    double sharpen_radius = 2.0;
    // Tiles to decode a run's video with in place of an automatic plan, as a decode restart
    // replays its saved run's so that each tile draws the noise it drew there: taken under
    // automatic tiling (VideoDecodeOptions::tile_frames unset) for a video decoded whole, when the
    // kernels and the device address them and their buffers fit the memory budget; otherwise the
    // decoder plans its own, with a warning. Unset, it plans.
    std::optional<DiffusionTiles> replay;
};

}  // namespace kinomtl::ltx2
