// LTX's conv video decoder on a small configuration of LTX's block order, with synthetic BF16
// weights in a checkpoint file keyed as LTX-2.3's ("vae.decoder.", an encoder tensor between the
// decoder's tensors and the latent statistics), against the same decoder computed in double on
// the CPU: latent denormalization, residual blocks with PixelNorm and SiLU (applied band by band
// in each convolution's scratch), the three kinds of depth-to-space upsampling with their frame
// drops, and unpatchify. It decodes as one tile, and as two tiles blended over their overlap
// where the tile plan places them, the same at any band size; without a tile length it takes
// the longest that fits its memory budget. A token-major copy of the latent, as the transformer
// leaves it, decodes to the same bits. An output convolution whose bias passes FP16's range,
// as an overflowing decoder's would, is refused as frames that are not finite, naming the tile.
// A diffusion VAE file is refused, naming the --video-vae value that decodes with it. The tile
// plan for a 721-frame decode is checked without the GPU, and so are a run's custom tiles over the
// latents it decodes, the clip's or each chunk's, which a run refuses before it starts.
#include "engine/models/ltx2/conv_video_decoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "tests/engine/kernels/winograd_reference.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using kernels::ChannelPlacement;
using kernels::VolumeShape;
using ltx2::ConvDecoderBlock;
using ltx2::ConvDecoderConfig;
using ltx2::ConvVideoDecoder;
using ltx2::TemporalTile;
using runtime::DType;
using test::Stored;

ConvDecoderConfig small_config() {
    using Kind = ConvDecoderBlock::Kind;
    ConvDecoderConfig config;
    config.latent_channels = 16;
    config.base_channels = 16;
    // LTX's order and channel divisors, one residual block per group.
    config.blocks = {
        {Kind::res, 1}, {Kind::compress_space, 2}, {Kind::res, 1}, {Kind::compress_time, 2},
        {Kind::res, 1}, {Kind::compress_all, 1},   {Kind::res, 1}, {Kind::compress_all, 2},
        {Kind::res, 1}};
    return config;
}

struct Conv {
    std::string key;
    int in;
    int out;
    ChannelPlacement placement;
    bool normalize;
    Stored weight;
    Stored bias;
};

// LTX's decoder graph: blocks run last to first; a res block is x + conv2(SiLU(PixelNorm(
// conv1(SiLU(PixelNorm(x)))))); a compress block convolves the residual stream to (stride
// product) times its channels over the divisor, then rearranges depth to space, dropping the first
// frame when it doubles time; the output convolution reads SiLU(PixelNorm(x)) and unpatchifies.
struct Model {
    struct Step {
        bool residual;
        std::size_t conv;
    };
    ConvDecoderConfig config;
    std::vector<Conv> convs;
    std::vector<Step> steps;
    Stored std_of_means;
    Stored mean_of_means;
};

Model make_model(const ConvDecoderConfig& config, std::uint64_t seed) {
    Model model;
    model.config = config;
    const auto add = [&](const std::string& key, int in, int out, ChannelPlacement placement,
                         bool normalize) {
        test::ConvWeights w = test::conv_weights(in, out, 27, seed);
        model.convs.push_back(
            {key, in, out, placement, normalize, std::move(w.weight), std::move(w.bias)});
        return model.convs.size() - 1;
    };
    int channels = config.bottleneck_channels();
    add("conv_in.conv", config.latent_channels, channels, ChannelPlacement::plain(), false);
    std::size_t index = 0;
    for (auto block = config.blocks.rbegin(); block != config.blocks.rend(); ++block, ++index) {
        const std::string prefix = "up_blocks." + std::to_string(index);
        if (block->kind == ConvDecoderBlock::Kind::res) {
            for (int r = 0; r < block->count; ++r) {
                const std::string res = prefix + ".res_blocks." + std::to_string(r);
                const std::size_t first =
                    add(res + ".conv1.conv", channels, channels, ChannelPlacement::plain(), true);
                add(res + ".conv2.conv", channels, channels, ChannelPlacement::plain(), true);
                model.steps.push_back({true, first});
            }
            continue;
        }
        const int t = block->kind == ConvDecoderBlock::Kind::compress_space ? 1 : 2;
        const int s = block->kind == ConvDecoderBlock::Kind::compress_time ? 1 : 2;
        const ChannelPlacement placement = ChannelPlacement::depth_to_space(t, s, s);
        const int out = channels / block->count;
        model.steps.push_back(
            {false, add(prefix + ".conv.conv", channels, out * t * s * s, placement, false)});
        channels = out;
    }
    add("conv_out.conv", channels, config.out_channels * config.patch_size * config.patch_size,
        ChannelPlacement::unpatchify(config.patch_size), true);
    auto [means, spreads] =
        test::latent_statistics(static_cast<std::size_t>(config.latent_channels), seed);
    model.mean_of_means = std::move(means);
    model.std_of_means = std::move(spreads);
    return model;
}

void write_checkpoint(const std::filesystem::path& path, const Model& model) {
    std::vector<runtime::TensorData> tensors;
    for (const Conv& conv : model.convs) {
        tensors.push_back({"vae.decoder." + conv.key + ".weight",
                           DType::bf16,
                           {conv.out, conv.in, 3, 3, 3},
                           test::as_bytes(conv.weight.bits)});
        tensors.push_back({"vae.decoder." + conv.key + ".bias",
                           DType::bf16,
                           {conv.out},
                           test::as_bytes(conv.bias.bits)});
    }
    // Sorts between the decoder and the statistics, as LTX's encoder does.
    static const std::vector<std::uint16_t> encoder(4096, 0x3F80);
    tensors.push_back(
        {"vae.encoder.conv_in.conv.weight", DType::bf16, {4096}, test::as_bytes(encoder)});
    test::add_statistics(tensors, "vae.", model.config.latent_channels, model.mean_of_means,
                         model.std_of_means);
    runtime::write_safetensors(path, nullptr, tensors);
}

// One convolution of the graph, applied to x.
std::vector<double> apply(const Conv& conv, const std::vector<double>& x, VolumeShape& shape) {
    const VolumeShape conv_shape{shape.frames, shape.height, shape.width, conv.out};
    const VolumeShape placed = conv.placement.output_shape(conv_shape);
    std::vector<double> y =
        test::place_exact(test::conv_exact(test::conv_input(x, shape, conv.normalize), shape,
                                           conv.weight.values, conv.bias.values, conv.out),
                          conv_shape, conv.placement, placed);
    shape = placed;
    return y;
}

// The decoder in double on latent frames [start, end) of `latent`, [C][F][H][W] as the GPU
// reads it (each value rounded to FP16 first): FHWC RGB frames.
std::vector<double> decode_exact(const Model& model, const std::vector<double>& latent,
                                 std::int64_t frames, std::int64_t height, std::int64_t width,
                                 std::int64_t start, std::int64_t end) {
    const std::int64_t C = model.config.latent_channels;
    VolumeShape shape{end - start, height, width, C};
    std::vector<double> x(static_cast<std::size_t>(shape.elements()));
    for (std::int64_t f = start; f < end; ++f) {
        for (std::int64_t yx = 0; yx < height * width; ++yx) {
            for (std::int64_t c = 0; c < C; ++c) {
                const double value =
                    latent[static_cast<std::size_t>((c * frames + f) * height * width + yx)];
                x[static_cast<std::size_t>(((f - start) * height * width + yx) * C + c)] =
                    value * model.std_of_means.values[static_cast<std::size_t>(c)] +
                    model.mean_of_means.values[static_cast<std::size_t>(c)];
            }
        }
    }
    x = apply(model.convs.front(), x, shape);
    for (const Model::Step& step : model.steps) {
        if (step.residual) {
            VolumeShape inner = shape;
            const std::vector<double> h = apply(model.convs[step.conv], x, inner);
            const std::vector<double> delta = apply(model.convs[step.conv + 1], h, inner);
            for (std::size_t index = 0; index < x.size(); ++index) {
                x[index] += delta[index];
            }
        } else {
            x = apply(model.convs[step.conv], x, shape);
        }
    }
    return apply(model.convs.back(), x, shape);
}

struct Collector : ltx2::FrameSink {
    std::vector<std::uint16_t> bits;
    std::int64_t next = 0;
    bool in_order = true;

    void consume(const runtime::TensorView& frames, std::int64_t first_frame) override {
        in_order = in_order && first_frame == next && frames.rank == 4 &&
                   frames.dtype == DType::f16 && frames.dim(3) == 3;
        next = first_frame + frames.dim(0);
        const auto data = frames.host.values<std::uint16_t>();
        bits.insert(bits.end(), data.begin(), data.begin() + frames.numel());
    }
};

// The decoder's accumulated FP16 Winograd rounding over its 16 convolutions measures 1.6% of the
// frames' RMS and 2.1% of their largest value here; a misrouted block, residual, frame or tile is
// wrong by the frames' full size.
constexpr double kRmsRelative = 1.0 / 16;
constexpr double kMaxRelative = 1.0 / 8;

// The tiles' CPU decodes assembled: each tile's frames weighted, summed, and divided by the
// weights' sum.
std::vector<double> assemble_exact(const Model& model, const std::vector<double>& latent,
                                   std::int64_t latent_frames,
                                   const std::vector<TemporalTile>& tiles, std::int64_t height,
                                   std::int64_t width, std::int64_t total,
                                   std::int64_t frame_elements) {
    std::vector<double> sum(static_cast<std::size_t>(total * frame_elements), 0.0);
    std::vector<double> weight(static_cast<std::size_t>(total), 0.0);
    for (const TemporalTile& tile : tiles) {
        const std::vector<double> decoded = decode_exact(model, latent, latent_frames, height,
                                                         width, tile.latent_start, tile.latent_end);
        for (std::int64_t f = 0; f < tile.frames(); ++f) {
            const double w = tile.weights[static_cast<std::size_t>(f)];
            weight[static_cast<std::size_t>(tile.frame_start + f)] += w;
            for (std::int64_t e = 0; e < frame_elements; ++e) {
                sum[static_cast<std::size_t>((tile.frame_start + f) * frame_elements + e)] +=
                    w * decoded[static_cast<std::size_t>(f * frame_elements + e)];
            }
        }
    }
    for (std::int64_t f = 0; f < total; ++f) {
        for (std::int64_t e = 0; e < frame_elements; ++e) {
            sum[static_cast<std::size_t>(f * frame_elements + e)] /=
                std::max(weight[static_cast<std::size_t>(f)], 1e-8);
        }
    }
    return sum;
}

// Decodes, checks the frames against the CPU decode with the decoder's plan, and returns them.
std::vector<std::uint16_t> check_decode(runtime::Gpu& gpu, const std::filesystem::path& checkpoint,
                                        const Model& model, std::int64_t latent_frames,
                                        const ConvVideoDecoder::Options& options,
                                        const std::string& name,
                                        ConvVideoDecoder::Memory* memory = nullptr) {
    constexpr std::int64_t kHeight = 1, kWidth = 2;
    const std::int64_t C = model.config.latent_channels;
    const Stored latent = test::normal_values(
        static_cast<std::size_t>(C * latent_frames * kHeight * kWidth), 1.0f, DType::bf16, 99);
    std::vector<double> rounded(latent.values.size());
    for (std::size_t index = 0; index < rounded.size(); ++index) {
        rounded[index] = static_cast<double>(static_cast<_Float16>(latent.values[index]));
    }
    runtime::Buffer latent_buffer = gpu.new_buffer(latent.bits.size() * 2, runtime::Storage::shared,
                                                   runtime::Residency::activations, "latent");
    latent_buffer.bytes().copy_from(
        std::as_bytes(std::span(latent.bits)).first(latent.bits.size() * 2));

    const runtime::SafetensorsFile file(checkpoint);
    ConvVideoDecoder decoder(gpu, file, model.config, options);
    Collector frames;
    decoder.decode(runtime::view(latent_buffer, DType::bf16, {C, latent_frames, kHeight, kWidth}),
                   frames);
    if (memory != nullptr) {
        *memory = decoder.memory();
    }

    // The CPU decode is the slow part of this test, and plans repeat, so each is computed once.
    const std::vector<TemporalTile> tiles =
        decoder.plan(latent_frames, kHeight, kWidth, decoder.memory().budget);
    const std::int64_t space = model.config.space_scale();
    const std::int64_t frame_elements = kHeight * space * kWidth * space * 3;
    const std::int64_t total = 1 + (latent_frames - 1) * model.config.time_scale();
    std::string key = std::to_string(latent_frames);
    for (const TemporalTile& tile : tiles) {
        key += ":" + std::to_string(tile.latent_start) + "-" + std::to_string(tile.latent_end);
    }
    static std::map<std::string, std::vector<double>> references;
    std::vector<double>& sum = references[key];
    if (sum.empty()) {
        sum = assemble_exact(model, rounded, latent_frames, tiles, kHeight, kWidth, total,
                             frame_elements);
    }
    KINOMTL_EXPECT(frames.in_order && frames.next == total && frames.bits.size() == sum.size(),
                   std::string(name) + ": the frames did not arrive once each, in order");
    if (frames.bits.size() != sum.size()) {
        return frames.bits;
    }
    const test::Deviation error =
        test::measure(runtime::HostBytes(std::as_bytes(std::span(frames.bits))), sum);
    std::print(
        "{}: {:d} tiles, {:d} frames of {:d} x {:d}; max |error| {:.3g} of max {:.3g} ({:.3g}), "
        "rms error {:.3g} of rms {:.3g} ({:.3g})\n",
        name.c_str(), tiles.size(), static_cast<long long>(total),
        static_cast<long long>(kHeight * space), static_cast<long long>(kWidth * space),
        error.max_abs, error.max_ref, error.max_abs / error.max_ref, error.rms, error.ref_rms,
        error.rms / error.ref_rms);
    KINOMTL_EXPECT(error.finite, std::string(name) + ": a frame is not finite");
    KINOMTL_EXPECT(error.rms <= kRmsRelative * error.ref_rms,
                   std::string(name) + ": the RMS error is too large");
    KINOMTL_EXPECT(error.max_abs <= kMaxRelative * error.max_ref,
                   std::string(name) + ": the largest error is too large");
    return frames.bits;
}

// The latent of check_decode, stored token-major [F * H * W, C] and decoded through
// channels_first_view, gives the bits the channels-first latent gives, in one tile and in two.
void check_token_major(runtime::Gpu& gpu, const std::filesystem::path& checkpoint,
                       const Model& model, std::int64_t latent_frames,
                       const ConvVideoDecoder::Options& options,
                       const std::vector<std::uint16_t>& expected, const std::string& name) {
    constexpr std::int64_t kHeight = 1, kWidth = 2;
    const std::int64_t C = model.config.latent_channels;
    const std::int64_t pixels = latent_frames * kHeight * kWidth;
    const Stored latent =
        test::normal_values(static_cast<std::size_t>(C * pixels), 1.0f, DType::bf16, 99);
    std::vector<std::uint16_t> tokens(latent.bits.size());
    for (std::int64_t c = 0; c < C; ++c) {
        for (std::int64_t p = 0; p < pixels; ++p) {
            tokens[static_cast<std::size_t>(p * C + c)] =
                latent.bits[static_cast<std::size_t>(c * pixels + p)];
        }
    }
    runtime::Buffer buffer = gpu.new_buffer(tokens.size() * 2, runtime::Storage::shared,
                                            runtime::Residency::activations, "token latent");
    buffer.bytes().copy_from(std::as_bytes(std::span(tokens)).first(tokens.size() * 2));
    const runtime::SafetensorsFile file(checkpoint);
    ConvVideoDecoder decoder(gpu, file, model.config, options);
    Collector frames;
    decoder.decode(ltx2::channels_first_view(runtime::view(buffer, DType::bf16, {pixels, C}),
                                             latent_frames, kHeight, kWidth),
                   frames);
    KINOMTL_EXPECT(frames.in_order && frames.bits == expected,
                   name + ": the token-major latent decodes to other bits");
}

ConvVideoDecoder::Options tiled(std::optional<std::int64_t> tile_frames, std::size_t band_budget) {
    ConvVideoDecoder::Options options;
    options.tile_frames = tile_frames;
    options.overlap_frames = 8;
    options.band_budget = band_budget;
    return options;
}

// Bands change which dispatch computes an output, never its arithmetic, at any budget; a shorter
// tile's bands can need more bytes than the longest tile's, and the scratch must hold them. At
// 1,314,030 bytes the first tile's output convolution takes two tile rows a band, more bytes than
// the longest tile's bands do (found by sweeping budgets against scratch sized for that tile).
void check_bands(runtime::Gpu& gpu, const std::filesystem::path& checkpoint, const Model& model) {
    const std::vector<std::uint16_t> reference = check_decode(
        gpu, checkpoint, model, 5, tiled(24, std::size_t{1} << 30), "one band a layer");
    for (const std::size_t budget : {std::size_t{40} << 10, std::size_t{100} << 10,
                                     std::size_t{240} << 10, std::size_t{1314030}}) {
        const std::string name = "bands of " + std::to_string(budget) + " bytes";
        KINOMTL_EXPECT(
            check_decode(gpu, checkpoint, model, 5, tiled(24, budget), name) == reference,
            name + ": the frames differ from one band a layer");
    }
}

// Without tile_frames the decoder takes the longest tile whose buffers fit its budget. Just below
// one tile's need it tiles, within the budget, and no longer tile length fits; with room for one
// tile it decodes one; a budget no tile fits is refused. Each decode matches the CPU decode with
// the decoder's plan, and the same frames as that tile length chosen explicitly.
void check_automatic_plan(runtime::Gpu& gpu, const std::filesystem::path& checkpoint,
                          const Model& model) {
    constexpr std::int64_t kFrames = 5, kHeight = 1, kWidth = 2;
    const runtime::SafetensorsFile file(checkpoint);
    const ConvVideoDecoder sizing(gpu, file, model.config, tiled(0, 64 << 10));
    const int scale = model.config.time_scale();
    const auto bytes = [&](std::int64_t tile) {
        return sizing.buffer_bytes(ltx2::plan_temporal_tiles(kFrames, scale, tile, 8), kHeight,
                                   kWidth);
    };
    const std::size_t one_tile = bytes(0);
    const std::int64_t decoded = 1 + (kFrames - 1) * scale;

    ConvVideoDecoder::Options options = tiled(std::nullopt, 64 << 10);
    options.memory_budget = one_tile - 1;
    const ConvVideoDecoder planner(gpu, file, model.config, options);
    const std::int64_t chosen = planner.tile_frames_for(kFrames, kHeight, kWidth, one_tile - 1);
    std::print("automatic plan: one tile needs {:d} bytes; under {:d} it takes {:d}-frame tiles\n",
               one_tile, one_tile - 1, static_cast<long long>(chosen));
    KINOMTL_EXPECT(chosen > 0 && bytes(chosen) <= one_tile - 1,
                   "just below one tile's need, the plan tiles within the budget");
    for (std::int64_t longer = chosen + scale; longer < decoded; longer += scale) {
        try {
            KINOMTL_EXPECT(bytes(longer) > one_tile - 1,
                           std::to_string(longer) + "-frame tiles also fit, and are longer");
        } catch (const Error&) {
            // A length whose plan puts a frame in three tiles is never chosen.
        }
    }
    const std::vector<std::uint16_t> automatic =
        check_decode(gpu, checkpoint, model, kFrames, options, "automatic plan, tiled");
    KINOMTL_EXPECT(
        automatic == check_decode(gpu, checkpoint, model, kFrames, tiled(chosen, 64 << 10),
                                  "that tile length, fixed"),
        "the automatic plan decodes other frames than its tile length chosen explicitly");

    options.memory_budget = one_tile;
    KINOMTL_EXPECT(
        check_decode(gpu, checkpoint, model, kFrames, options,
                     "automatic plan, room for one tile") ==
            check_decode(gpu, checkpoint, model, kFrames, tiled(0, 64 << 10), "one tile, fixed"),
        "with room for one tile the automatic plan is not one tile");

    try {
        planner.tile_frames_for(kFrames, kHeight, kWidth, bytes(24) / 4);
        KINOMTL_EXPECT(false, "a budget no tile fits was accepted");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("no temporal tile fits") != std::string::npos,
                       std::string("the refusal names the budget: ") + error.what());
    }
}

// 128-frame tiles overlapping by 8 on a 721-frame video (91 latent frames): six tiles of 128
// decoded frames plus a leading context frame, starting every 15 latent frames, whose weights in
// each overlap sum to 1.
void check_production_plan() {
    const std::vector<TemporalTile> tiles = ltx2::plan_temporal_tiles(91, 8, 128, 8);
    const std::array<std::int64_t, 6> starts = {0, 112, 232, 352, 472, 592};
    KINOMTL_EXPECT(tiles.size() == 6, "721 frames decode in six tiles");
    std::vector<double> coverage(721, 0.0);
    for (std::size_t index = 0; index < tiles.size() && index < 6; ++index) {
        KINOMTL_EXPECT(tiles[index].frame_start == starts[index] &&
                           tiles[index].frames() == (index == 0 ? 121 : 129),
                       "tile " + std::to_string(index) + " starts at frame " +
                           std::to_string(tiles[index].frame_start) + " with " +
                           std::to_string(tiles[index].frames()) + " frames");
        for (std::int64_t f = 0; f < tiles[index].frames(); ++f) {
            coverage[static_cast<std::size_t>(tiles[index].frame_start + f)] +=
                tiles[index].weights[static_cast<std::size_t>(f)];
        }
    }
    double worst = 0.0;
    for (const double total : coverage) {
        worst = std::max(worst, std::fabs(total - 1.0));
    }
    KINOMTL_EXPECT(worst <= 1e-6, "every frame's weights sum to 1");
    try {
        ltx2::plan_temporal_tiles(5, 8, 16, 8);
        KINOMTL_EXPECT(false, "a plan putting a frame in three tiles was accepted");
    } catch (const Error&) {
    }
}

// A run's custom tiles over the latents it decodes, checked before the run as the decoder would
// refuse them after it (check_conv_decode_tiles): 32-frame tiles overlapping by 16, no more than
// twice the overlap, decode 41 frames in two tiles but put a frame of 49 or 721 in three; 40 by 16
// and the documented 256 by 24 decode 721; automatic and single tiles always pass. A chunked run
// that decodes as chunks takes each chunk's tiles, and one that decodes whole the clip's.
void check_run_tiles() {
    using ltx2::check_conv_decode_tiles;
    const ltx2::VideoDecodeOptions half{.tile_frames = 32, .overlap_frames = 16};
    const std::string three =
        "temporal tiles of 32 frames overlapping by 16 put a frame in three tiles; use longer "
        "tiles or a shorter overlap";
    check_conv_decode_tiles(41, std::nullopt, half);
    test::expect_refused([&] { check_conv_decode_tiles(49, std::nullopt, half); },
                         "32 by 16 over 49 frames", three);
    test::expect_refused([&] { check_conv_decode_tiles(721, std::nullopt, half); },
                         "32 by 16 over 721 frames", three);
    check_conv_decode_tiles(721, std::nullopt, {.tile_frames = 40, .overlap_frames = 16});
    check_conv_decode_tiles(721, std::nullopt, {.tile_frames = 256, .overlap_frames = 24});
    check_conv_decode_tiles(721, std::nullopt, {.overlap_frames = 16});
    check_conv_decode_tiles(721, std::nullopt, {.tile_frames = 0, .overlap_frames = 16});
    // 65 frames in three chunks of 33 frames, 5 latent frames each, which take two tiles apiece.
    ltx2::GenerateRequest::Chunks chunks{.frames = 33, .carry_frames = 17, .blend_frames = 9};
    check_conv_decode_tiles(65, chunks, half);
    chunks.decode = ltx2::ChunkDecode::whole;
    test::expect_refused([&] { check_conv_decode_tiles(65, chunks, half); },
                         "32 by 16 over a whole 65-frame chunked clip", three);
    test::expect_refused([&] { check_conv_decode_tiles(64, chunks, half); },
                         "a chunk layout the run refuses", "8k + 1");
}

// The output convolution's bias past FP16's range: the decode refuses the tile's frames.
void check_overflow(runtime::Gpu& gpu, const std::filesystem::path& directory, const Model& model) {
    Model loud = model;
    test::fill_bf16(loud.convs.back().bias, 1.0e6f);
    const std::filesystem::path path = directory / "loud_decoder.safetensors";
    write_checkpoint(path, loud);
    constexpr std::int64_t kFrames = 3, kHeight = 1, kWidth = 2;
    const std::int64_t C = loud.config.latent_channels;
    const Stored latent = test::normal_values(
        static_cast<std::size_t>(C * kFrames * kHeight * kWidth), 1.0f, DType::bf16, 99);
    runtime::Buffer latent_buffer = gpu.new_buffer(latent.bits.size() * 2, runtime::Storage::shared,
                                                   runtime::Residency::activations, "latent");
    latent_buffer.bytes().copy_from(
        std::as_bytes(std::span(latent.bits)).first(latent.bits.size() * 2));
    std::string refusal;
    try {
        const runtime::SafetensorsFile file(path);
        ConvVideoDecoder decoder(gpu, file, loud.config, tiled(0, 64 << 10));
        Collector frames;
        decoder.decode(runtime::view(latent_buffer, DType::bf16, {C, kFrames, kHeight, kWidth}),
                       frames);
    } catch (const Error& error) {
        refusal = error.what();
    }
    KINOMTL_EXPECT(refusal.contains("tile 1 decoded to frames that are not finite"),
                   "an output past FP16's range is refused: " + refusal);
}

// A diffusion VAE file, whose decoder's conv_in is a linear layer, before any GPU work.
void check_diffusion_file(runtime::Gpu& gpu, const std::filesystem::path& directory,
                          const Model& model) {
    const std::filesystem::path path = directory / "diffusion_vae.safetensors";
    const std::vector<std::uint16_t> values(4, 0);
    const runtime::TensorData tensor{
        "decoder.conv_in.weight", DType::bf16, {2, 2}, test::as_bytes(values)};
    runtime::write_safetensors(path, nullptr, std::span(&tensor, 1));
    test::expect_refused(
        [&] {
            const runtime::SafetensorsFile file(path);
            ConvVideoDecoder decoder(gpu, file, model.config, tiled(0, 64 << 10));
        },
        "a diffusion VAE file",
        "has no conv video decoder (no conv_in.conv.weight); it holds the diffusion video "
        "decoder, which --video-vae diffusion decodes with");
}

}  // namespace

int main() {
    return kinomtl::test::run("conv_video_decoder", [] {
        check_production_plan();
        check_run_tiles();
        const test::TemporaryDirectory directory;
        const Model model = make_model(small_config(), 7);
        const std::filesystem::path checkpoint = directory.path / "decoder.safetensors";
        write_checkpoint(checkpoint, model);
        runtime::Gpu gpu;
        const std::vector<std::uint16_t> one =
            check_decode(gpu, checkpoint, model, 3, tiled(0, 64 << 10), "one tile");
        const std::vector<std::uint16_t> two =
            check_decode(gpu, checkpoint, model, 5, tiled(24, 64 << 10), "two tiles, blended");
        check_token_major(gpu, checkpoint, model, 3, tiled(0, 64 << 10), one, "one tile");
        check_token_major(gpu, checkpoint, model, 5, tiled(24, 64 << 10), two, "two tiles");
        check_bands(gpu, checkpoint, model);
        check_automatic_plan(gpu, checkpoint, model);
        check_overflow(gpu, directory.path, model);
        check_diffusion_file(gpu, directory.path, model);
    });
}
