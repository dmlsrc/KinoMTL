#include "engine/models/ltx2/conv_video_decoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "engine/models/ltx2/model_files.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::ChannelPlacement;
using kernels::VolumeShape;
using kernels::WinogradConv3d;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using runtime::TensorView;

// PixelNorm's epsilon in LTX's video VAE.
constexpr float kPixelNormEps = 1e-8f;
// Layers whose transformed filters would take at least this many bytes rebuild them per call.
constexpr std::size_t kTransientFilterBytes = std::size_t{384} << 20;
constexpr int kTransientSlab = 512;

constexpr Require require("LTX conv video decoder: ");

// Ones, with linear fades over the first ramp_left and the last ramp_right values, computed in
// double and rounded to float.
std::vector<float> trapezoid(std::int64_t length, std::int64_t ramp_left, std::int64_t ramp_right,
                             bool left_starts_from_0) {
    ramp_left = std::min(ramp_left, length);
    ramp_right = std::min(ramp_right, length);
    std::vector<double> values(static_cast<std::size_t>(length), 1.0);
    if (ramp_left > 0) {
        const std::int64_t count = left_starts_from_0 ? ramp_left + 1 : ramp_left + 2;
        std::vector<double> fade;
        for (std::int64_t index = 0; index + 1 < count; ++index) {
            fade.push_back(static_cast<double>(index) / static_cast<double>(count - 1));
        }
        if (!left_starts_from_0) {
            fade.erase(fade.begin());
        }
        const auto ramp = std::min<std::size_t>(static_cast<std::size_t>(ramp_left), fade.size());
        for (std::size_t index = 0; index < ramp; ++index) {
            values[index] *= fade[index];
        }
    }
    if (ramp_right > 0) {
        const std::int64_t start = length - ramp_right;
        for (std::int64_t index = 1; index <= ramp_right; ++index) {
            values[static_cast<std::size_t>(start + index - 1)] *=
                static_cast<double>(ramp_right + 1 - index) / static_cast<double>(ramp_right + 1);
        }
    }
    std::vector<float> weights(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        weights[index] = static_cast<float>(std::clamp(values[index], 0.0, 1.0));
    }
    return weights;
}

std::string conv_key(std::size_t block, std::size_t residual, int which) {
    return "up_blocks." + std::to_string(block) + ".res_blocks." + std::to_string(residual) +
           ".conv" + std::to_string(which) + ".conv";
}

}  // namespace

ConvDecoderConfig ConvDecoderConfig::ltx() {
    using Kind = ConvDecoderBlock::Kind;
    ConvDecoderConfig config;
    config.blocks = {
        {Kind::res, 4}, {Kind::compress_space, 2}, {Kind::res, 6}, {Kind::compress_time, 2},
        {Kind::res, 4}, {Kind::compress_all, 1},   {Kind::res, 2}, {Kind::compress_all, 2},
        {Kind::res, 2},
    };
    return config;
}

int ConvDecoderConfig::bottleneck_channels() const {
    int channels = base_channels;
    for (const ConvDecoderBlock& block : blocks) {
        if (block.kind != ConvDecoderBlock::Kind::res) {
            channels *= block.count;
        }
    }
    return channels;
}

int ConvDecoderConfig::time_scale() const {
    int scale = 1;
    for (const ConvDecoderBlock& block : blocks) {
        if (block.kind == ConvDecoderBlock::Kind::compress_time ||
            block.kind == ConvDecoderBlock::Kind::compress_all) {
            scale *= 2;
        }
    }
    return scale;
}

int ConvDecoderConfig::space_scale() const {
    int scale = patch_size;
    for (const ConvDecoderBlock& block : blocks) {
        if (block.kind == ConvDecoderBlock::Kind::compress_space ||
            block.kind == ConvDecoderBlock::Kind::compress_all) {
            scale *= 2;
        }
    }
    return scale;
}

std::vector<TemporalTile> plan_temporal_tiles(std::int64_t latent_frames, int time_scale,
                                              std::int64_t tile_frames,
                                              std::int64_t overlap_frames) {
    require(latent_frames >= 1, "a latent needs at least one frame");
    require(time_scale >= 1, "the time scale must be positive");
    const auto decoded = [&](std::int64_t frames) { return 1 + (frames - 1) * time_scale; };
    if (tile_frames == 0) {
        return {{0, latent_frames, 0,
                 std::vector<float>(static_cast<std::size_t>(decoded(latent_frames)), 1.0f)}};
    }
    require(tile_frames >= 16 && tile_frames % time_scale == 0 && overlap_frames >= 0 &&
                overlap_frames % time_scale == 0 && overlap_frames < tile_frames,
            "a temporal tile of " + std::to_string(tile_frames) + " frames overlapping by " +
                std::to_string(overlap_frames) + " needs at least 16 frames, both multiples of " +
                std::to_string(time_scale) + ", and an overlap shorter than the tile");
    const std::int64_t tile = tile_frames / time_scale;
    const std::int64_t overlap = overlap_frames / time_scale;

    // Tiles every tile - overlap latent frames, the last ending at the latent's end, with ramps as
    // long as the actual overlaps.
    std::vector<std::int64_t> starts, ends;
    if (latent_frames <= tile) {
        starts = {0};
        ends = {latent_frames};
    } else {
        for (std::int64_t start = 0;; start += tile - overlap) {
            const std::int64_t end = std::min(start + tile, latent_frames);
            starts.push_back(start);
            ends.push_back(end);
            if (end >= latent_frames) {
                break;
            }
        }
    }
    std::vector<std::int64_t> left(starts.size(), 0), right(starts.size(), 0);
    for (std::size_t index = 1; index < starts.size(); ++index) {
        left[index] = right[index - 1] = ends[index - 1] - starts[index];
    }
    // Every tile after the first starts one latent frame early.
    for (std::size_t index = 1; index < starts.size(); ++index) {
        if (starts[index] > 0) {
            starts[index] -= 1;
            left[index] += 1;
        }
    }
    // Where each tile's frames go and their weights.
    std::vector<TemporalTile> tiles;
    for (std::size_t index = 0; index < starts.size(); ++index) {
        const std::int64_t frame_start = starts[index] == 0 ? 0 : starts[index] * time_scale;
        const std::int64_t frame_stop = ends[index] <= 1 ? 1 : decoded(ends[index]);
        const std::int64_t ramp_left = left[index] > 0 ? 1 + (left[index] - 1) * time_scale : 0;
        const std::int64_t ramp_right = right[index] * time_scale;
        TemporalTile planned{starts[index], ends[index], frame_start,
                             trapezoid(frame_stop - frame_start, ramp_left, ramp_right, true)};
        // A tile decodes to as many frames as it places.
        require(planned.frames() == decoded(ends[index] - starts[index]),
                "a temporal tile's frames do not match its latent frames");
        tiles.push_back(std::move(planned));
    }
    // The decoder blends each overlap from two tiles only.
    for (std::size_t index = 2; index < tiles.size(); ++index) {
        require(
            tiles[index].frame_start >= tiles[index - 2].frame_start + tiles[index - 2].frames(),
            "temporal tiles of " + std::to_string(tile_frames) + " frames overlapping by " +
                std::to_string(overlap_frames) +
                " put a frame in three tiles; use longer tiles or a shorter overlap");
    }
    return tiles;
}

struct ConvVideoDecoder::Layers {
    struct Step {
        enum class Kind { res_block, upsample };
        Kind kind;
        std::size_t conv;  // a residual block's conv1 (conv2 follows), or the upsampler
    };
    std::vector<std::unique_ptr<WinogradConv3d>> convs;  // conv_in first, conv_out last
    std::vector<Step> steps;                             // the layers between them
};

ConvVideoDecoder::ConvVideoDecoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& checkpoint,
                                   const ConvDecoderConfig& config, const Options& options)
    : gpu_(gpu), config_(config), options_(options), layers_(std::make_unique<Layers>()) {
    require(config.latent_channels > 0 && config.base_channels > 0 && config.out_channels > 0 &&
                config.patch_size > 0 && !config.blocks.empty(),
            "the decoder configuration is empty");
    for (const ConvDecoderBlock& block : config.blocks) {
        require(block.count > 0, "every decoder block needs a positive count");
    }
    // The tile plan must be valid before any GPU work.
    if (options_.tile_frames) {
        plan_temporal_tiles(2, config_.time_scale(), *options_.tile_frames,
                            options_.overlap_frames);
    }
    require(options_.overlap_frames >= 0 && options_.overlap_frames % config_.time_scale() == 0,
            "the temporal overlap must be a non-negative multiple of " +
                std::to_string(config_.time_scale()) + " frames");

    // Key prefixes: a full checkpoint holds the VAE under "vae.", a conv VAE file has none.
    const std::string decoder = video_decoder_prefix(checkpoint, VideoDecoderKind::conv);
    require(!decoder.empty(), checkpoint.path().string() +
                                  " has no conv video decoder (no conv_in.conv.weight)" +
                                  other_video_decoder_note(checkpoint, VideoDecoderKind::conv));
    windows_ = std::make_unique<runtime::FileWindows>(
        gpu, checkpoint, Residency::weights,
        [&](const runtime::TensorInfo& tensor) { return tensor.name.starts_with(decoder); });
    memory_.mapped += windows_->mapped_bytes();
    kernels_ = std::make_unique<VaeKernels>(gpu);
    finite_ = std::make_unique<kernels::FiniteCheck>(gpu, kernels_->winograd.values);

    std::set<std::string> used;
    const auto add_conv = [&](const std::string& key, int in_channels, int out_channels,
                              ChannelPlacement placement, bool normalize) {
        const TensorView weight = windows_->view(decoder + key + ".weight");
        const TensorView bias = windows_->view(decoder + key + ".bias");
        require(weight.rank == 5 && weight.dim(0) == out_channels && weight.dim(1) == in_channels &&
                    weight.dim(2) == 3 && weight.dim(3) == 3 && weight.dim(4) == 3,
                decoder + key + ".weight is " + weight.describe() + ", not [" +
                    std::to_string(out_channels) + ", " + std::to_string(in_channels) +
                    ", 3, 3, 3]");
        used.insert(decoder + key + ".weight");
        used.insert(decoder + key + ".bias");
        const std::size_t filter_bytes =
            std::size_t{384} * static_cast<std::size_t>(in_channels) * out_channels;
        const int slab = !options_.resident_filters && filter_bytes >= kTransientFilterBytes
                             ? kTransientSlab
                             : 0;
        const bool fp32 = options_.fp32_transforms == Fp32Transforms::all ||
                          (options_.fp32_transforms == Fp32Transforms::output &&
                           placement.kind == ChannelPlacement::Kind::unpatchify);
        const std::optional<float> pixel_norm =
            normalize ? std::optional<float>(kPixelNormEps) : std::nullopt;
        layers_->convs.push_back(std::make_unique<WinogradConv3d>(
            gpu, kernels_->winograd, weight, bias,
            WinogradConv3d::Options{placement, slab, fp32, pixel_norm}, key));
        return layers_->convs.size() - 1;
    };

    int channels = config.bottleneck_channels();
    add_conv("conv_in.conv", config.latent_channels, channels, ChannelPlacement::plain(), false);
    std::size_t index = 0;
    for (auto block = config.blocks.rbegin(); block != config.blocks.rend(); ++block, ++index) {
        if (block->kind == ConvDecoderBlock::Kind::res) {
            for (int residual = 0; residual < block->count; ++residual) {
                const std::size_t first =
                    add_conv(conv_key(index, static_cast<std::size_t>(residual), 1), channels,
                             channels, ChannelPlacement::plain(), true);
                add_conv(conv_key(index, static_cast<std::size_t>(residual), 2), channels, channels,
                         ChannelPlacement::plain(), true);
                layers_->steps.push_back({Layers::Step::Kind::res_block, first});
            }
            continue;
        }
        const bool time = block->kind != ConvDecoderBlock::Kind::compress_space;
        const bool space = block->kind != ConvDecoderBlock::Kind::compress_time;
        const ChannelPlacement placement =
            ChannelPlacement::depth_to_space(time ? 2 : 1, space ? 2 : 1, space ? 2 : 1);
        require(channels % block->count == 0, std::to_string(channels) +
                                                  " channels do not divide by " +
                                                  std::to_string(block->count));
        const int out = channels / block->count;
        const std::size_t conv = add_conv("up_blocks." + std::to_string(index) + ".conv.conv",
                                          channels, out * placement.factor(), placement, false);
        layers_->steps.push_back({Layers::Step::Kind::upsample, conv});
        channels = out;
    }
    require(channels == config.base_channels,
            "the decoder blocks end at " + std::to_string(channels) + " channels, not the base " +
                std::to_string(config.base_channels));
    add_conv("conv_out.conv", channels, config.out_channels * config.patch_size * config.patch_size,
             ChannelPlacement::unpatchify(config.patch_size), true);

    // Anything else under the decoder's prefix belongs to an architecture this is not.
    const std::vector<std::string> unexpected = runtime::unused_tensors(checkpoint, decoder, used);
    require(unexpected.empty(), checkpoint.path().string() + " has " +
                                    std::to_string(unexpected.size()) +
                                    " decoder tensors this decoder does not use, such as " +
                                    (unexpected.empty() ? std::string() : unexpected.front()));

    // The statistics, each layer's bias, and the filters of every layer that keeps them.
    runtime::CommandBuffer commands = gpu.begin("prepare conv decoder weights");
    statistics_ = latent_statistics(gpu, kernels_->winograd.values, commands, checkpoint,
                                    config.latent_channels);
    for (const auto& conv : layers_->convs) {
        conv->prepare(commands);
        memory_.filters += conv->resident_bytes();
    }
    gpu.wait(gpu.commit(commands));
}

ConvVideoDecoder::~ConvVideoDecoder() = default;

// What a decode's buffers must hold, the largest over its tiles: the two slots, the Winograd
// scratch with a band's normalized rows, and the overlap the previous tile leaves.
struct ConvVideoDecoder::Needs {
    std::int64_t slot_elements = 0;
    std::size_t transformed_bytes = 0;
    std::size_t product_bytes = 0;
    std::size_t filter_bytes = 0;
    std::size_t normalized_bytes = 0;
    std::int64_t overlap_frames = 0;
    std::int64_t frame_elements = 0;

    std::size_t overlap_bytes() const {
        return static_cast<std::size_t>(overlap_frames * frame_elements) * 2;
    }
    std::size_t total() const {
        const std::size_t overlap =
            overlap_frames > 0
                ? 2 * overlap_bytes() + static_cast<std::size_t>(2 * overlap_frames) * sizeof(float)
                : 0;
        return 2 * static_cast<std::size_t>(slot_elements) * 2 + transformed_bytes + product_bytes +
               filter_bytes + normalized_bytes + overlap;
    }
};

ConvVideoDecoder::Needs ConvVideoDecoder::needs(const std::vector<TemporalTile>& tiles,
                                                std::int64_t latent_height,
                                                std::int64_t latent_width) const {
    Needs need;
    const auto& convs = layers_->convs;
    const auto through = [&](const WinogradConv3d& conv, const VolumeShape& input) {
        const WinogradConv3d::Bands bands = conv.bands(input, options_.band_budget);
        need.transformed_bytes = std::max(need.transformed_bytes, bands.transformed_bytes);
        need.product_bytes = std::max(need.product_bytes, bands.product_bytes);
        need.filter_bytes = std::max(need.filter_bytes, conv.filter_scratch_bytes());
        need.normalized_bytes =
            std::max(need.normalized_bytes, conv.normalized_bytes(input, bands.rows));
        const VolumeShape output = conv.output_shape(input);
        need.slot_elements = std::max(need.slot_elements, output.elements());
        return output;
    };
    // Every distinct tile length: a shorter tile's smaller rows can fit more of them in a band, so
    // its bands can take more bytes than the longest tile's.
    std::vector<std::int64_t> lengths;
    for (std::size_t index = 0; index < tiles.size(); ++index) {
        const std::int64_t length = tiles[index].latent_end - tiles[index].latent_start;
        if (std::find(lengths.begin(), lengths.end(), length) == lengths.end()) {
            lengths.push_back(length);
        }
        if (index + 1 < tiles.size()) {
            need.overlap_frames =
                std::max(need.overlap_frames, tiles[index].frame_start + tiles[index].frames() -
                                                  tiles[index + 1].frame_start);
        }
    }
    for (const std::int64_t length : lengths) {
        const VolumeShape latent_shape{length, latent_height, latent_width,
                                       config_.latent_channels};
        need.slot_elements = std::max(need.slot_elements, latent_shape.elements());
        VolumeShape x = through(*convs.front(), latent_shape);
        for (const Layers::Step& step : layers_->steps) {
            if (step.kind == Layers::Step::Kind::res_block) {
                through(*convs[step.conv + 1], through(*convs[step.conv], x));
            } else {
                x = through(*convs[step.conv], x);
            }
        }
        through(*convs.back(), x);
    }
    need.frame_elements = latent_height * config_.space_scale() * latent_width *
                          config_.space_scale() * config_.out_channels;
    return need;
}

std::size_t ConvVideoDecoder::buffer_bytes(const std::vector<TemporalTile>& tiles,
                                           std::int64_t latent_height,
                                           std::int64_t latent_width) const {
    return needs(tiles, latent_height, latent_width).total();
}

std::size_t ConvVideoDecoder::memory_budget() const {
    return decode_memory_budget(gpu_, options_.memory_budget);
}

std::int64_t ConvVideoDecoder::tile_frames_for(std::int64_t latent_frames,
                                               std::int64_t latent_height,
                                               std::int64_t latent_width,
                                               std::size_t budget) const {
    if (options_.tile_frames) {
        return *options_.tile_frames;
    }
    const int scale = config_.time_scale();
    // The longest tile that fits: the whole latent first, then shorter tiles a latent frame at a
    // time, skipping lengths whose plan would put a frame in three tiles.
    const std::size_t whole =
        buffer_bytes(plan_temporal_tiles(latent_frames, scale, 0, options_.overlap_frames),
                     latent_height, latent_width);
    if (whole <= budget) {
        return 0;
    }
    const std::int64_t decoded = 1 + (latent_frames - 1) * scale;
    for (std::int64_t tile = (decoded - 1) / scale * scale;
         tile >= 16 && tile > options_.overlap_frames; tile -= scale) {
        std::vector<TemporalTile> tiles;
        try {
            tiles = plan_temporal_tiles(latent_frames, scale, tile, options_.overlap_frames);
        } catch (const Error&) {
            continue;
        }
        if (buffer_bytes(tiles, latent_height, latent_width) <= budget) {
            return tile;
        }
    }
    throw Error("LTX conv video decoder: no temporal tile fits the " +
                std::to_string(budget >> 20) + " MiB the decode may take; one tile would need " +
                std::to_string(whole >> 20) + " MiB");
}

std::vector<TemporalTile> ConvVideoDecoder::plan(std::int64_t latent_frames,
                                                 std::int64_t latent_height,
                                                 std::int64_t latent_width,
                                                 std::size_t budget) const {
    return plan_temporal_tiles(latent_frames, config_.time_scale(),
                               tile_frames_for(latent_frames, latent_height, latent_width, budget),
                               options_.overlap_frames);
}

void ConvVideoDecoder::decode(const TensorView& latent, FrameSink& sink) {
    require(readable_latent(latent) && latent.dim(0) == config_.latent_channels &&
                latent.numel() > 0 &&
                (latent.dtype == DType::f32 || latent.dtype == DType::bf16 ||
                 latent.dtype == DType::f16),
            "the latent must be F32, BF16 or F16 [" + std::to_string(config_.latent_channels) +
                ", F, H, W], dense or token-major, not " + latent.describe());
    const std::size_t budget = memory_budget();
    const std::int64_t tile_frames =
        tile_frames_for(latent.dim(1), latent.dim(2), latent.dim(3), budget);
    const std::vector<TemporalTile> tiles = plan_temporal_tiles(
        latent.dim(1), config_.time_scale(), tile_frames, options_.overlap_frames);
    const Needs need = needs(tiles, latent.dim(2), latent.dim(3));
    const auto& convs = layers_->convs;
    const std::int64_t longest_overlap = need.overlap_frames;
    const std::int64_t slot_elements = need.slot_elements;
    const std::size_t transformed_bytes = need.transformed_bytes;
    const std::size_t product_bytes = need.product_bytes;
    const std::size_t filter_bytes = need.filter_bytes;
    memory_.budget = budget;
    memory_.tiles = tiles.size();
    memory_.tile_frames = tile_frames;
    const std::int64_t height = latent.dim(2) * config_.space_scale();
    const std::int64_t width = latent.dim(3) * config_.space_scale();
    const std::int64_t frame_elements = height * width * config_.out_channels;
    const auto slot_bytes = static_cast<std::size_t>(slot_elements) * 2;
    std::array<Buffer, 2> slots = {
        gpu_.new_buffer(slot_bytes, Storage::shared, Residency::activations, "decoder slot 0"),
        gpu_.new_buffer(slot_bytes, Storage::shared, Residency::activations, "decoder slot 1")};
    kernels::WinogradScratch scratch;
    scratch.transformed = gpu_.new_buffer(transformed_bytes, Storage::gpu_only,
                                          Residency::activations, "Winograd input band");
    scratch.product = gpu_.new_buffer(product_bytes, Storage::gpu_only, Residency::activations,
                                      "Winograd product band");
    if (filter_bytes > 0) {
        scratch.filters = gpu_.new_buffer(filter_bytes, Storage::gpu_only, Residency::activations,
                                          "Winograd filter slab");
    }
    if (need.normalized_bytes > 0) {
        scratch.normalized = gpu_.new_buffer(need.normalized_bytes, Storage::gpu_only,
                                             Residency::activations, "normalized band rows");
    }
    Buffer tail, blended, weights;
    const std::size_t overlap_bytes =
        static_cast<std::size_t>(longest_overlap * frame_elements) * 2;
    if (longest_overlap > 0) {
        // The previous tile's last frames outlive its slot, which the next tile overwrites.
        tail = gpu_.new_buffer(overlap_bytes, Storage::shared, Residency::activations,
                               "previous tile's overlap");
        blended = gpu_.new_buffer(overlap_bytes, Storage::shared, Residency::activations,
                                  "blended overlap");
        weights = gpu_.new_buffer(static_cast<std::size_t>(2 * longest_overlap) * sizeof(float),
                                  Storage::shared, Residency::activations, "overlap weights");
    }
    memory_.activations = 2 * slot_bytes;
    memory_.scratch = transformed_bytes + product_bytes + filter_bytes + need.normalized_bytes;
    memory_.frames = longest_overlap > 0 ? 2 * overlap_bytes + weights.size() : 0;

    const TensorView statistics =
        runtime::view(statistics_, DType::f32, {2, config_.latent_channels});
    std::int64_t tail_start = 0;
    std::int64_t tail_frames = 0;
    std::vector<float> tail_weights;
    for (std::size_t index = 0; index < tiles.size(); ++index) {
        const TemporalTile& tile = tiles[index];
        const std::string label =
            "decode tile " + std::to_string(index + 1) + " of " + std::to_string(tiles.size());
        int x_slot = 1;
        VolumeShape x;
        std::uint64_t last = 0;
        {
            const VolumeShape latent_tile{tile.latent_end - tile.latent_start, latent.dim(2),
                                          latent.dim(3), latent.dim(0)};
            runtime::CommandBuffer commands = gpu_.begin(label + ": conv_in");
            const TensorView input = runtime::view(slots[0], DType::f16, latent_tile.extents());
            encode_latent_in(*kernels_, commands, latent, tile.latent_start, statistics, input);
            x = convs.front()->output_shape(latent_tile);
            const WinogradConv3d& conv = *convs.front();
            conv.encode(commands, input, runtime::view(slots[1], DType::f16, x.extents()), nullptr,
                        scratch, conv.bands(latent_tile, options_.band_budget).rows);
            last = gpu_.commit(commands);
        }
        for (const Layers::Step& step : layers_->steps) {
            runtime::CommandBuffer commands = gpu_.begin(label + ": " + convs[step.conv]->label());
            const TensorView x_view = runtime::view(slots[x_slot], DType::f16, x.extents());
            if (step.kind == Layers::Step::Kind::res_block) {
                const WinogradConv3d& conv1 = *convs[step.conv];
                const WinogradConv3d& conv2 = *convs[step.conv + 1];
                // Each normalizes its input band by band, so h may follow x in the other slot
                // and conv2 may add x back in place.
                const TensorView h_view = runtime::view(slots[1 - x_slot], DType::f16, x.extents());
                conv1.encode(commands, x_view, h_view, nullptr, scratch,
                             conv1.bands(x, options_.band_budget).rows);
                conv2.encode(commands, h_view, x_view, &x_view, scratch,
                             conv2.bands(x, options_.band_budget).rows);
            } else {
                const WinogradConv3d& conv = *convs[step.conv];
                const VolumeShape y = conv.output_shape(x);
                conv.encode(commands, x_view,
                            runtime::view(slots[1 - x_slot], DType::f16, y.extents()), nullptr,
                            scratch, conv.bands(x, options_.band_budget).rows);
                x = y;
                x_slot = 1 - x_slot;
            }
            last = gpu_.commit(commands);
        }
        const WinogradConv3d& conv_out = *convs.back();
        const VolumeShape rgb = conv_out.output_shape(x);
        {
            runtime::CommandBuffer commands = gpu_.begin(label + ": conv_out");
            const TensorView x_view = runtime::view(slots[x_slot], DType::f16, x.extents());
            const TensorView rgb_view = runtime::view(slots[1 - x_slot], DType::f16, rgb.extents());
            conv_out.encode(commands, x_view, rgb_view, nullptr, scratch,
                            conv_out.bands(x, options_.band_budget).rows);
            finite_->encode(commands, rgb_view);
            last = gpu_.commit(commands);
        }
        gpu_.wait(last);

        const Buffer& frames = slots[1 - x_slot];
        require(rgb.frames == tile.frames() && rgb.height == height && rgb.width == width,
                "tile " + std::to_string(index) + " decoded to " + rgb.describe());
        const auto frame_bytes = frames.bytes();
        const auto frame_size = static_cast<std::size_t>(frame_elements) * 2;
        const auto frame_view = [&](runtime::HostBytes base, std::uint64_t address,
                                    std::int64_t first, std::int64_t count) {
            const std::int64_t shape[] = {count, height, width, config_.out_channels};
            return TensorView::dense(DType::f16, shape,
                                     address + static_cast<std::uint64_t>(first) * frame_size,
                                     base.subspan(static_cast<std::size_t>(first) * frame_size));
        };
        if (finite_->first()) {
            throw Error("LTX conv video decoder: tile " + std::to_string(index + 1) +
                        " decoded to frames that are not finite; the FP16 decoder overflowed");
        }

        const std::int64_t tile_end = tile.frame_start + tile.frames();
        const std::int64_t emit_end =
            index + 1 < tiles.size() ? tiles[index + 1].frame_start : tile_end;
        std::int64_t cursor = tile.frame_start;
        if (tail_frames > 0) {
            require(tail_start == tile.frame_start,
                    "a tile does not start where the previous one's overlap does");
            for (std::int64_t frame = 0; frame < tail_frames; ++frame) {
                weights.bytes().store<float>(static_cast<std::size_t>(frame),
                                             tail_weights[static_cast<std::size_t>(frame)]);
                weights.bytes().store<float>(static_cast<std::size_t>(tail_frames + frame),
                                             tile.weights[static_cast<std::size_t>(frame)]);
            }
            const std::int64_t shape[] = {tail_frames, frame_elements};
            runtime::CommandBuffer commands = gpu_.begin(label + ": blend");
            encode_blend_frames(
                *kernels_, commands, runtime::view(tail, DType::f16, shape),
                TensorView::dense(DType::f16, shape, frames.gpu_address(), frame_bytes),
                runtime::view(weights, DType::f32, {2, tail_frames}),
                runtime::view(blended, DType::f16, shape));
            gpu_.wait(gpu_.commit(commands));
            sink.consume(frame_view(blended.bytes(), blended.gpu_address(), 0, tail_frames),
                         tile.frame_start);
            cursor += tail_frames;
        }
        // Frames no other tile covers carry weight 1, so they leave as decoded.
        for (std::int64_t frame = cursor; frame < emit_end; ++frame) {
            require(tile.weights[static_cast<std::size_t>(frame - tile.frame_start)] == 1.0f,
                    "a frame outside the overlaps has a blend weight other than 1");
        }
        if (emit_end > cursor) {
            sink.consume(frame_view(frame_bytes, frames.gpu_address(), cursor - tile.frame_start,
                                    emit_end - cursor),
                         cursor);
        }
        tail_frames = tile_end - emit_end;
        tail_start = emit_end;
        tail_weights.assign(tile.weights.begin() + (emit_end - tile.frame_start),
                            tile.weights.end());
        if (tail_frames > 0) {
            // Copied on the GPU, after this tile's blend read the last tail and before the next
            // tile's decode reuses the frames' slot: the queue runs the copy in between.
            const std::int64_t shape[] = {tail_frames, frame_elements};
            const std::uint64_t first =
                frames.gpu_address() +
                static_cast<std::uint64_t>(emit_end - tile.frame_start) * frame_size;
            runtime::CommandBuffer commands = gpu_.begin(label + ": tail");
            kernels::encode_map(kernels_->winograd.values, commands,
                                TensorView::dense(DType::f16, shape, first, nullptr),
                                runtime::view(tail, DType::f16, shape));
            gpu_.commit(commands);
        }
    }
}

}  // namespace kinomtl::ltx2
