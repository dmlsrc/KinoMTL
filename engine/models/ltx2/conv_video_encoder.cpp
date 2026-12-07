#include "engine/models/ltx2/conv_video_encoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <string_view>

#include "engine/models/ltx2/video_decoding.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::ChannelPlacement;
using kernels::is_f16_dense;
using kernels::VolumeShape;
using kernels::WinogradConv3d;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using runtime::TensorView;

// PixelNorm's epsilon in LTX's video VAE.
constexpr float kPixelNormEps = 1e-8f;

constexpr Require require("LTX conv video encoder: ");

// The F16 view of `elements` values at the start of `buffer`, as a volume.
TensorView volume_view(const Buffer& buffer [[clang::lifetimebound]], const VolumeShape& shape) {
    return runtime::view(buffer, DType::f16, shape.extents());
}

}  // namespace

ConvEncoderConfig ConvEncoderConfig::ltx() {
    using Kind = ConvEncoderBlock::Kind;
    ConvEncoderConfig config;
    config.blocks = {
        {Kind::res, 4}, {Kind::compress_space, 2}, {Kind::res, 6}, {Kind::compress_time, 2},
        {Kind::res, 4}, {Kind::compress_all, 2},   {Kind::res, 2}, {Kind::compress_all, 1},
        {Kind::res, 2},
    };
    return config;
}

ConvEncoderConfig ConvEncoderConfig::ltx(const runtime::SafetensorsFile& file) {
    ConvEncoderConfig config = ltx();
    const std::string encoder = runtime::first_prefix(
        file, {"vae.encoder.", "vae_encoder.", "encoder."}, "conv_in.conv.weight");
    require(!encoder.empty(),
            file.path().string() + " has no conv video encoder (no conv_in.conv.weight)");
    const runtime::TensorInfo& conv_in = file.tensor(encoder + "conv_in.conv.weight");
    require(conv_in.shape.size() == 5 && conv_in.shape[0] > 0 && conv_in.shape[0] <= 1 << 16,
            file.path().string() + ": " + encoder + "conv_in.conv.weight must be [C, " +
                std::to_string(config.in_channels * config.patch_size * config.patch_size) +
                ", 3, 3, 3]");
    config.base_channels = static_cast<int>(conv_in.shape[0]);
    return config;
}

int ConvEncoderConfig::time_scale() const {
    int scale = 1;
    for (const ConvEncoderBlock& block : blocks) {
        if (block.kind == ConvEncoderBlock::Kind::compress_time ||
            block.kind == ConvEncoderBlock::Kind::compress_all) {
            scale *= 2;
        }
    }
    return scale;
}

int ConvEncoderConfig::space_scale() const {
    int scale = patch_size;
    for (const ConvEncoderBlock& block : blocks) {
        if (block.kind == ConvEncoderBlock::Kind::compress_space ||
            block.kind == ConvEncoderBlock::Kind::compress_all) {
            scale *= 2;
        }
    }
    return scale;
}

// The encoder's layers in the order it runs them: conv_in, then each block's residual blocks
// (conv1 then conv2, the block's input added back) or downsampling (the space-to-depth mean of
// its input, then its convolution stored space-to-depth with that mean added), then conv_out.
struct ConvVideoEncoder::Layers {
    struct Step {
        enum class Kind { conv, res_block, downsample };
        Kind kind;
        std::size_t conv;  // the convolution, or a residual block's conv1 (conv2 follows)
        ChannelPlacement placement;
        int out_channels;  // a downsampling's output channels
    };
    // Each convolution's weights and options for one image, from which the frames' are built.
    struct ConvSpec {
        TensorView weight;
        TensorView bias;
        WinogradConv3d::Options options;
        std::string key;
        bool halves_time;  // a downsampling that halves time
    };
    std::vector<std::unique_ptr<WinogradConv3d>> convs;  // one image's: summed taps
    std::vector<ConvSpec> specs;                         // in the order of convs
    // The same convolutions over several frames, causal in time, built by the first such encode.
    std::vector<std::unique_ptr<WinogradConv3d>> frame_convs;
    std::vector<Step> steps;  // conv_in first, conv_out last
};

ConvVideoEncoder::ConvVideoEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                                   const ConvEncoderConfig& config, const Options& options)
    : gpu_(gpu), config_(config), options_(options), layers_(std::make_unique<Layers>()) {
    require(config.in_channels > 0 && config.latent_channels > 0 && config.base_channels > 0 &&
                config.patch_size > 0 && !config.blocks.empty(),
            "the encoder configuration is empty");
    require(config.latent_channels % 4 == 0, "the latent channels must be a multiple of 4, not " +
                                                 std::to_string(config.latent_channels));
    for (const ConvEncoderBlock& block : config.blocks) {
        require(block.count > 0, "every encoder block needs a positive count");
    }
    require(options.filter_slab > 0, "the filter slab must be positive");

    // Key prefixes: a full checkpoint holds the VAE under "vae.", a conv VAE file has none.
    const std::string encoder = runtime::first_prefix(
        file, {"vae.encoder.", "vae_encoder.", "encoder."}, "conv_in.conv.weight");
    require(!encoder.empty(),
            file.path().string() + " has no conv video encoder (no conv_in.conv.weight)");
    windows_ = std::make_unique<runtime::FileWindows>(
        gpu, file, Residency::weights,
        [&](const runtime::TensorInfo& tensor) { return tensor.name.starts_with(encoder); });
    kernels_ = std::make_unique<VaeKernels>(gpu);
    finite_ = std::make_unique<kernels::FiniteCheck>(gpu, kernels_->winograd.values);

    std::set<std::string> used;
    // `out_kept` below the weight's output channels keeps the first ones, as conv_out keeps the
    // means and drops the log variance.
    const auto add_conv = [&](const std::string& key, int in_channels, int out_channels,
                              ChannelPlacement placement, bool normalize, int out_kept = 0) {
        TensorView weight = windows_->view(encoder + key + ".weight");
        TensorView bias = windows_->view(encoder + key + ".bias");
        require(weight.rank == 5 && weight.dim(0) == out_channels && weight.dim(1) == in_channels &&
                    weight.dim(2) == 3 && weight.dim(3) == 3 && weight.dim(4) == 3 &&
                    bias.rank == 1 && bias.dim(0) == out_channels,
                encoder + key + " is " + weight.describe() + " and " + bias.describe() + ", not [" +
                    std::to_string(out_channels) + ", " + std::to_string(in_channels) +
                    ", 3, 3, 3] and [" + std::to_string(out_channels) + "]");
        used.insert(encoder + key + ".weight");
        used.insert(encoder + key + ".bias");
        if (out_kept > 0) {
            const std::int64_t weight_shape[] = {out_kept, in_channels, 3, 3, 3};
            const std::int64_t bias_shape[] = {out_kept};
            weight = TensorView::dense(weight.dtype, weight_shape, weight.address, weight.host);
            bias = TensorView::dense(bias.dtype, bias_shape, bias.address, bias.host);
        }
        WinogradConv3d::Options conv_options;
        conv_options.placement = placement;
        conv_options.filter_slab = options_.filter_slab;
        conv_options.pixel_norm = normalize ? std::optional<float>(kPixelNormEps) : std::nullopt;
        conv_options.sum_taps = true;
        conv_options.fp32_transform =
            options_.fp32_transforms == Fp32Transforms::all ||
            (options_.fp32_transforms == Fp32Transforms::output && key == "conv_out.conv");
        layers_->convs.push_back(std::make_unique<WinogradConv3d>(gpu, kernels_->winograd, weight,
                                                                  bias, conv_options, key));
        layers_->specs.push_back(
            {weight, bias, conv_options, key,
             placement.kind == ChannelPlacement::Kind::space_to_depth && placement.stride_t > 1});
        return layers_->convs.size() - 1;
    };

    using Step = Layers::Step;
    const int patch_channels = config.in_channels * config.patch_size * config.patch_size;
    int channels = config.base_channels;
    layers_->steps.push_back(
        {Step::Kind::conv,
         add_conv("conv_in.conv", patch_channels, channels, ChannelPlacement::plain(), false),
         ChannelPlacement::plain(), channels});
    for (std::size_t index = 0; index < config.blocks.size(); ++index) {
        const ConvEncoderBlock& block = config.blocks[index];
        const std::string prefix = "down_blocks." + std::to_string(index);
        if (block.kind == ConvEncoderBlock::Kind::res) {
            for (int residual = 0; residual < block.count; ++residual) {
                const std::string name = prefix + ".res_blocks." + std::to_string(residual);
                const std::size_t first = add_conv(name + ".conv1.conv", channels, channels,
                                                   ChannelPlacement::plain(), true);
                add_conv(name + ".conv2.conv", channels, channels, ChannelPlacement::plain(), true);
                layers_->steps.push_back(
                    {Step::Kind::res_block, first, ChannelPlacement::plain(), channels});
            }
            continue;
        }
        const bool time = block.kind != ConvEncoderBlock::Kind::compress_space;
        const bool space = block.kind != ConvEncoderBlock::Kind::compress_time;
        const ChannelPlacement placement =
            ChannelPlacement::space_to_depth(time ? 2 : 1, space ? 2 : 1, space ? 2 : 1);
        const int out = channels * block.count;
        require(out % placement.factor() == 0 && (channels * placement.factor()) % out == 0,
                prefix + ": " + std::to_string(channels) + " channels cannot compress to " +
                    std::to_string(out));
        const std::size_t conv =
            add_conv(prefix + ".conv.conv", channels, out / placement.factor(), placement, false);
        layers_->steps.push_back({Step::Kind::downsample, conv, placement, out});
        channels = out;
    }
    layers_->steps.push_back({Step::Kind::conv,
                              add_conv("conv_out.conv", channels, config.latent_channels + 1,
                                       ChannelPlacement::plain(), true, config.latent_channels),
                              ChannelPlacement::plain(), config.latent_channels});

    // Anything else under the encoder's prefix belongs to an architecture this is not.
    const std::vector<std::string> unexpected = runtime::unused_tensors(file, encoder, used);
    require(unexpected.empty(), file.path().string() + " has " + std::to_string(unexpected.size()) +
                                    " encoder tensors this encoder does not use, such as " +
                                    (unexpected.empty() ? std::string() : unexpected.front()));

    // The statistics and each layer's bias; the filters stay transient.
    runtime::CommandBuffer commands = gpu.begin("prepare conv encoder weights");
    statistics_ =
        latent_statistics(gpu, kernels_->winograd.values, commands, file, config.latent_channels);
    for (const auto& conv : layers_->convs) {
        conv->prepare(commands);
    }
    gpu.wait(gpu.commit(commands));
}

ConvVideoEncoder::~ConvVideoEncoder() = default;

void ConvVideoEncoder::build_frame_convs() {
    if (!layers_->frame_convs.empty()) {
        return;
    }
    std::vector<std::unique_ptr<WinogradConv3d>> convs;
    convs.reserve(layers_->specs.size());
    for (const Layers::ConvSpec& spec : layers_->specs) {
        WinogradConv3d::Options options = spec.options;
        options.sum_taps = false;
        options.causal_time = true;
        options.repeat_first_frame = spec.halves_time;
        convs.push_back(std::make_unique<WinogradConv3d>(gpu_, kernels_->winograd, spec.weight,
                                                         spec.bias, options, spec.key));
    }
    runtime::CommandBuffer commands = gpu_.begin("prepare conv encoder frame weights");
    for (const auto& conv : convs) {
        conv->prepare(commands);
    }
    gpu_.wait(gpu_.commit(commands));
    layers_->frame_convs = std::move(convs);
}

void ConvVideoEncoder::encode(const TensorView& pixels, const TensorView& latent) {
    const int patch = config_.patch_size;
    const int scale = config_.space_scale() / patch;
    const int time = config_.time_scale();
    const int patch_channels = config_.in_channels * patch * patch;
    // An image is [H / p, W / p, C p^2]; frames add a leading F.
    const bool frames = pixels.rank == 4;
    const int row_dim = frames ? 1 : 0;
    require((frames ? is_f16_dense(pixels, 4) : is_f16_dense(pixels, 3)) &&
                pixels.dim(row_dim + 2) == patch_channels && pixels.dim(0) > 0 &&
                pixels.dim(row_dim) > 0 && pixels.dim(row_dim + 1) > 0 &&
                pixels.dim(row_dim) % scale == 0 && pixels.dim(row_dim + 1) % scale == 0 &&
                (!frames || (pixels.dim(0) - 1) % time == 0),
            "the pixels must be dense F16 [H / " + std::to_string(patch) + ", W / " +
                std::to_string(patch) + ", " + std::to_string(patch_channels) + "], or [F, H / " +
                std::to_string(patch) + ", W / " + std::to_string(patch) + ", " +
                std::to_string(patch_channels) + "] with F = 1 + " + std::to_string(time) +
                " k, with sides divisible by " + std::to_string(scale) + ", not " +
                pixels.describe());
    const VolumeShape in{frames ? pixels.dim(0) : 1, pixels.dim(row_dim), pixels.dim(row_dim + 1),
                         pixels.dim(row_dim + 2)};
    const VolumeShape out{1 + (in.frames - 1) / time, in.height / scale, in.width / scale,
                          config_.latent_channels};
    require(frames ? is_f16_dense(latent, 4) && latent.dim(0) == out.frames &&
                         latent.dim(1) == out.height && latent.dim(2) == out.width &&
                         latent.dim(3) == out.channels
                   : is_f16_dense(latent, 3) && latent.dim(0) == out.height &&
                         latent.dim(1) == out.width && latent.dim(2) == out.channels,
            "the latent must be dense F16 [" +
                (frames ? std::to_string(out.frames) + ", " : std::string()) +
                std::to_string(out.height) + ", " + std::to_string(out.width) + ", " +
                std::to_string(out.channels) + "], not " + latent.describe());
    // One frame takes the image's summed taps; several, the causal convolutions.
    if (in.frames > 1) {
        build_frame_convs();
    }

    // Each layer's shapes, and the slots and scratch the largest needs. The residual stream is
    // FP32 from the last downsampling on (Options::fp32_tail), in a buffer of its own.
    using Step = Layers::Step;
    const auto& convs = in.frames > 1 ? layers_->frame_convs : layers_->convs;
    std::size_t tail = layers_->steps.size();
    if (options_.fp32_tail) {
        for (std::size_t index = 0; index < layers_->steps.size(); ++index) {
            if (layers_->steps[index].kind == Step::Kind::downsample) {
                tail = index;
            }
        }
    }
    std::int64_t slot_elements = 0;
    std::int64_t stream_elements = 0;
    WinogradConv3d::Bands most{};
    std::size_t filter_bytes = 0;
    std::size_t normalized_bytes = 0;
    std::vector<int> band_rows;
    const auto plan = [&](const WinogradConv3d& conv, const VolumeShape& input) {
        const WinogradConv3d::Bands bands = conv.bands(input, options_.band_budget);
        band_rows.push_back(bands.rows);
        most.transformed_bytes = std::max(most.transformed_bytes, bands.transformed_bytes);
        most.product_bytes = std::max(most.product_bytes, bands.product_bytes);
        filter_bytes = std::max(filter_bytes, conv.filter_scratch_bytes());
        normalized_bytes = std::max(normalized_bytes, conv.normalized_bytes(input, bands.rows));
        const VolumeShape output = conv.output_shape(input);
        slot_elements = std::max(slot_elements, output.elements());
        return output;
    };
    VolumeShape shape = in;
    for (std::size_t index = 0; index < layers_->steps.size(); ++index) {
        const Step& step = layers_->steps[index];
        if (step.kind == Step::Kind::res_block) {
            plan(*convs[step.conv + 1], plan(*convs[step.conv], shape));
        } else {
            shape = plan(*convs[step.conv], shape);
        }
        if (index >= tail && index + 1 < layers_->steps.size()) {
            stream_elements = std::max(stream_elements, shape.elements());
        }
    }
    require(shape == out, "the layers end at " + shape.describe() + ", not " + out.describe());

    const auto bytes = [](std::size_t n) { return std::max<std::size_t>(n, 16); };
    std::array<Buffer, 2> slots = {
        gpu_.new_buffer(bytes(static_cast<std::size_t>(slot_elements) * 2), Storage::gpu_only,
                        Residency::activations, "conv encoder slot 0"),
        gpu_.new_buffer(bytes(static_cast<std::size_t>(slot_elements) * 2), Storage::gpu_only,
                        Residency::activations, "conv encoder slot 1")};
    Buffer stream =
        gpu_.new_buffer(bytes(static_cast<std::size_t>(stream_elements) * 4), Storage::gpu_only,
                        Residency::activations, "conv encoder FP32 stream");
    kernels::WinogradScratch scratch;
    scratch.transformed = gpu_.new_buffer(bytes(most.transformed_bytes), Storage::gpu_only,
                                          Residency::activations, "conv encoder transformed");
    scratch.product = gpu_.new_buffer(bytes(most.product_bytes), Storage::gpu_only,
                                      Residency::activations, "conv encoder product");
    scratch.filters = gpu_.new_buffer(bytes(filter_bytes), Storage::gpu_only,
                                      Residency::activations, "conv encoder filters");
    scratch.normalized = gpu_.new_buffer(bytes(normalized_bytes), Storage::gpu_only,
                                         Residency::activations, "conv encoder normalized");
    scratch_bytes_ = slots[0].size() + slots[1].size() + stream.size() +
                     scratch.transformed.size() + scratch.product.size() + scratch.filters.size() +
                     scratch.normalized.size();

    runtime::CommandBuffer commands = gpu_.begin("conv video encode");
    std::size_t next_band = 0;
    // The current activation, and its slot, -1 for the pixels.
    TensorView x = TensorView::dense(DType::f16, in.extents(), pixels.address, pixels.host);
    int current = -1;
    shape = in;
    for (std::size_t index = 0; index < layers_->steps.size(); ++index) {
        const Step& step = layers_->steps[index];
        const bool last = index + 1 == layers_->steps.size();
        if (step.kind == Step::Kind::res_block) {
            const WinogradConv3d& conv1 = *convs[step.conv];
            const WinogradConv3d& conv2 = *convs[step.conv + 1];
            const int other = current == 0 ? 1 : 0;
            const TensorView inner = volume_view(slots[other], conv1.output_shape(shape));
            conv1.encode(commands, x, inner, nullptr, scratch, band_rows[next_band++]);
            conv2.encode(commands, inner, x, &x, scratch, band_rows[next_band++]);
            continue;
        }
        const WinogradConv3d& conv = *convs[step.conv];
        const VolumeShape output_shape = conv.output_shape(shape);
        const int target = current == 0 ? 1 : 0;
        TensorView output = volume_view(slots[target], output_shape);
        if (last) {
            output = TensorView::dense(DType::f16, out.extents(), latent.address, latent.host);
        } else if (index >= tail) {
            output = runtime::view(stream, DType::f32, output_shape.extents());
        }
        if (step.kind == Step::Kind::downsample) {
            encode_space_to_depth_mean(*kernels_, commands, x, step.placement, output);
            conv.encode(commands, x, output, &output, scratch, band_rows[next_band++]);
        } else {
            conv.encode(commands, x, output, nullptr, scratch, band_rows[next_band++]);
        }
        x = output;
        current = target;
        shape = output_shape;
    }
    // The means into the model's latent space, in place.
    const std::int64_t tokens = out.frames * out.height * out.width;
    const TensorView means = TensorView::dense(
        DType::f16, std::vector<std::int64_t>{tokens, out.channels}, latent.address, latent.host);
    encode_latent_out(*kernels_, commands, means,
                      runtime::view(statistics_, DType::f32, {2, out.channels}), means);
    finite_->encode(commands, latent);
    gpu_.wait(gpu_.commit(commands));
    require(!finite_->first(), "the latent of " + std::to_string(in.frames) + " frame" +
                                   (in.frames == 1 ? "" : "s") + " of " +
                                   std::to_string(in.width * patch) + "x" +
                                   std::to_string(in.height * patch) + " is not finite");
}

}  // namespace kinomtl::ltx2
