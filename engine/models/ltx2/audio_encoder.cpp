#include "engine/models/ltx2/audio_encoder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/winograd.hpp"
#include "engine/layers/conv1d.hpp"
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

constexpr Require require("LTX audio encoder: ");

constexpr std::string_view kEncoder = "audio_vae.encoder.";
constexpr std::string_view kStatistics = "audio_vae.per_channel_statistics.";
// Bounds on what ltx(file) looks for: levels, and residual blocks a level.
constexpr int kMaxLevels = 16;
constexpr int kMaxBlocks = 64;

std::string key(std::string_view prefix, const std::string& name) {
    return std::string(prefix) + name;
}

// Whether `view` is dense F32 of rank `rank` on the GPU, at an address aligned to its elements.
bool is_f32_dense(const TensorView& view, int rank) {
    return view.dtype == DType::f32 && view.rank == rank && view.is_dense() && view.address != 0 &&
           view.address % 4 == 0;
}

}  // namespace

AudioEncoderConfig AudioEncoderConfig::ltx() { return {}; }

AudioEncoderConfig AudioEncoderConfig::ltx(const runtime::SafetensorsFile& file) {
    AudioEncoderConfig config = ltx();
    const std::string where = file.path().string() + ": ";
    const runtime::TensorInfo* conv_in = file.find(key(kEncoder, "conv_in.conv.weight"));
    require(conv_in != nullptr,
            where + "no audio VAE encoder (no " + key(kEncoder, "conv_in.conv.weight") + ")");
    // A level's first block's conv1 marks it; a block's conv1, the block.
    const auto conv1 = [&](int level, int block) {
        return file.find(key(kEncoder, "down." + std::to_string(level) + ".block." +
                                           std::to_string(block) + ".conv1.conv.weight"));
    };
    const auto square = [](const runtime::TensorInfo& tensor) {
        return tensor.shape.size() == 4 && tensor.shape[0] > 0 && tensor.shape[0] <= 1 << 16 &&
               tensor.shape[1] > 0 && tensor.shape[1] <= 1 << 16 &&
               tensor.shape[2] == tensor.shape[3];
    };
    require(square(*conv_in) && conv_in->shape[1] <= 2,
            where + "conv_in's weight must be [C, 1 or 2, 3, 3]");
    config.base_channels = static_cast<int>(conv_in->shape[0]);
    config.in_channels = static_cast<int>(conv_in->shape[1]);
    int levels = 0;
    while (levels < kMaxLevels && conv1(levels, 0) != nullptr) {
        ++levels;
    }
    int blocks = 0;
    while (blocks < kMaxBlocks && conv1(0, blocks) != nullptr) {
        ++blocks;
    }
    require(levels > 0 && levels < kMaxLevels && blocks > 0 && blocks < kMaxBlocks,
            where + "the encoder's levels and blocks are not down.L.block.B, 1 to " +
                std::to_string(kMaxLevels - 1) + " levels of 1 to " +
                std::to_string(kMaxBlocks - 1) + " blocks");
    config.res_blocks = blocks;
    config.channel_multipliers.clear();
    for (int level = 0; level < levels; ++level) {
        const runtime::TensorInfo& first = *conv1(level, 0);
        require(square(first) && first.shape[0] % config.base_channels == 0,
                where + "level " + std::to_string(level) + "'s width " +
                    std::to_string(first.shape[0]) + " is not a multiple of the base channels " +
                    std::to_string(config.base_channels));
        config.channel_multipliers.push_back(
            static_cast<int>(first.shape[0] / config.base_channels));
    }
    const runtime::TensorInfo* conv_out = file.find(key(kEncoder, "conv_out.conv.weight"));
    require(conv_out != nullptr && square(*conv_out) && conv_out->shape[0] % 2 == 0,
            where + "conv_out's weight must be [2 Z, C, 3, 3], the means and log-variances");
    config.latent_channels = static_cast<int>(conv_out->shape[0] / 2);
    const runtime::TensorInfo* statistics = file.find(key(kStatistics, "mean-of-means"));
    require(
        statistics != nullptr && statistics->shape.size() == 1 && statistics->shape[0] > 0 &&
            statistics->shape[0] <= 1 << 20 && statistics->shape[0] % config.latent_channels == 0,
        where +
            "the latent statistics must be [Z M], Z = " + std::to_string(config.latent_channels));
    const auto bins = static_cast<int>(statistics->shape[0] / config.latent_channels);
    config.mel_bins = bins << (levels - 1);
    return config;
}

int AudioEncoderConfig::top_channels() const {
    require(!channel_multipliers.empty(), "the encoder has no levels");
    return base_channels * channel_multipliers.back();
}

int AudioEncoderConfig::latent_bins() const {
    require(levels() > 0, "the encoder has no levels");
    return mel_bins >> (levels() - 1);
}

int AudioEncoderConfig::latent_features() const {
    return kernels::i32(kernels::checked_product({latent_channels, latent_bins()}, "features"),
                        "latent features");
}

std::int64_t AudioEncoderConfig::resampled_frames(std::int64_t frames, int rate) const {
    return rate == sample_rate ? frames : kernels::resampled_frames(frames, rate, sample_rate);
}

std::int64_t AudioEncoderConfig::mel_frames(std::int64_t samples) const {
    require(samples >= 0 && hop > 0, "mel frames need a positive hop and samples");
    return 1 + samples / hop;
}

std::int64_t AudioEncoderConfig::latent_frames(std::int64_t mel_frames) const {
    std::int64_t frames = mel_frames;
    for (int level = 1; level < levels(); ++level) {
        frames = (frames + 1) / 2;
    }
    return frames;
}

kernels::MelScale AudioEncoderConfig::mel_scale() const {
    return {sample_rate, n_fft, mel_bins, f_min, f_max};
}

std::vector<std::function<void()>> AudioEncoder::pipeline_builds(
    const kernels::ProductKernels& kernels, const AudioEncoderConfig& config) {
    // A block that changes the channels adds its input through a 1x1 shortcut convolution, FP16
    // weights with a bias, from FP16 rows into FP16 rows; the first level's first block starts at
    // the base channels.
    bool shortcut = false;
    int channels = config.base_channels;
    for (const int multiplier : config.channel_multipliers) {
        shortcut = shortcut || config.base_channels * multiplier != channels;
        channels = config.base_channels * multiplier;
    }
    if (!shortcut) {
        return {};
    }
    return {[&kernels] {
        layers::LayerOutput out;
        out.output.dtype = DType::f16;
        (void)layers::Conv1d::build_for(kernels, DType::f16, true, DType::f16, out);
    }};
}

// The encoder as a fixed sequence: conv_in, then steps (residual blocks and downsamplings), then
// conv_out. A residual block's shortcut, when its width changes, is a 1x1 product.
struct AudioEncoder::Layers {
    struct Step {
        enum class Kind { res_block, downsample };
        Kind kind;
        std::size_t conv;   // a block's conv1 (conv2 follows), or the downsampling
        int shortcut = -1;  // a block's 1x1 shortcut, or -1
        std::string label;
    };
    std::vector<std::unique_ptr<WinogradConv3d>> convs;  // conv_in first, conv_out last
    std::vector<std::unique_ptr<layers::Conv1d>> shortcuts;
    std::vector<Step> steps;
};

// One encode's buffers: three activation slots (the log-mel in slot 0, front-end audio in slot 2
// while the front end runs), the Winograd scratch, each convolution's band rows in the order they
// run, and the means conv_out writes in FP32.
struct AudioEncoder::Plan {
    VolumeShape input;
    std::array<Buffer, 3> slots;
    kernels::WinogradScratch scratch;
    std::vector<int> band_rows;
    VolumeShape means_shape;
    Buffer means;
};

AudioEncoder::AudioEncoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                           const AudioEncoderConfig& config, const Options& options)
    : gpu_(gpu), config_(config), options_(options), layers_(std::make_unique<Layers>()) {
    require(config.in_channels >= 1 && config.in_channels <= 2 && config.base_channels > 0 &&
                config.levels() > 0 && config.res_blocks > 0 && config.latent_channels > 0 &&
                config.mel_bins > 0 && config.latent_bins() > 0,
            "the encoder configuration is empty");
    for (const int multiplier : config.channel_multipliers) {
        require(multiplier > 0, "the channel multipliers must be positive");
    }
    require(config.sample_rate > 0 && config.hop > 0 && config.log_floor > 0.0f,
            "the front end needs a positive rate, hop and floor");
    require(options.filter_slab >= 0, "the filter slab cannot be negative");
    require(file.find(key(kEncoder, "conv_in.conv.weight")) != nullptr,
            file.path().string() + " has no audio VAE encoder (no " +
                key(kEncoder, "conv_in.conv.weight") + ")");
    require(file.find(key(kStatistics, "mean-of-means")) != nullptr,
            file.path().string() + " has no audio latent statistics");
    windows_ = std::make_unique<runtime::FileWindows>(
        gpu, file, Residency::weights, [&](const runtime::TensorInfo& tensor) {
            return tensor.name.starts_with(kEncoder) || tensor.name.starts_with(kStatistics);
        });
    memory_.mapped += windows_->mapped_bytes();
    kernels_ = std::make_unique<VaeKernels>(gpu);
    spectrogram_ = std::make_unique<kernels::SpectrogramKernels>(gpu);
    finite_ = std::make_unique<kernels::FiniteCheck>(gpu, kernels_->winograd.values);
    products_ = std::make_unique<kernels::ProductKernels>(gpu);

    // What the GPU copies into F32 as the weights are prepared: the patchified statistics, one per
    // (channel, latent bin) feature, stds then means.
    std::vector<std::pair<TensorView, TensorView>> copies;
    const std::int64_t features = config.latent_features();
    statistics_ = gpu.new_buffer(2 * static_cast<std::size_t>(features) * sizeof(float),
                                 Storage::shared, Residency::weights, "audio latent statistics");
    {
        std::size_t offset = 0;
        for (const char* name : {"std-of-means", "mean-of-means"}) {
            const TensorView view = windows_->view(key(kStatistics, name));
            require(view.rank == 1 && view.dim(0) == features, key(kStatistics, name) + " is " +
                                                                   view.describe() + ", not [" +
                                                                   std::to_string(features) + "]");
            copies.emplace_back(view, runtime::view(statistics_, DType::f32, {features}, offset));
            offset += static_cast<std::size_t>(features) * sizeof(float);
        }
    }

    std::set<std::string> used;
    const auto weight_of = [&](const std::string& name, int out, int in, int size) {
        const TensorView weight = windows_->view(key(kEncoder, name + ".weight"));
        require(weight.rank == 4 && weight.dim(0) == out && weight.dim(1) == in &&
                    weight.dim(2) == size && weight.dim(3) == size,
                key(kEncoder, name) + ".weight is " + weight.describe() + ", not [" +
                    std::to_string(out) + ", " + std::to_string(in) + ", " + std::to_string(size) +
                    ", " + std::to_string(size) + "]");
        const TensorView bias = windows_->view(key(kEncoder, name + ".bias"));
        require(bias.rank == 1 && bias.dim(0) == out, key(kEncoder, name) + ".bias is " +
                                                          bias.describe() + ", not [" +
                                                          std::to_string(out) + "]");
        used.insert(key(kEncoder, name + ".weight"));
        used.insert(key(kEncoder, name + ".bias"));
        return std::pair{weight, bias};
    };
    const std::optional<float> eps = config.pixel_norm_eps;
    // A causal 3x3 convolution of `in` to `out` channels; with `kept` below `out`, only its first
    // `kept` output channels, as conv_out keeps the means and never computes the log-variances.
    const auto add_conv = [&](const std::string& name, int in, int out, bool normalize,
                              ChannelPlacement placement, int kept = 0) {
        auto [weight, bias] = weight_of(name, out, in, 3);
        if (kept > 0) {
            const std::int64_t weight_shape[] = {kept, in, 3, 3};
            const std::int64_t bias_shape[] = {kept};
            weight = TensorView::dense(weight.dtype, weight_shape, weight.address, weight.host);
            bias = TensorView::dense(bias.dtype, bias_shape, bias.address, bias.host);
        }
        WinogradConv3d::Options conv;
        conv.placement = placement;
        conv.filter_slab = options.filter_slab;
        conv.pixel_norm = normalize ? eps : std::nullopt;
        conv.causal = true;
        conv.fp32_transform =
            options.fp32_transforms == Fp32Transforms::all ||
            (options.fp32_transforms == Fp32Transforms::output && name == "conv_out.conv");
        layers_->convs.push_back(
            std::make_unique<WinogradConv3d>(gpu, kernels_->winograd, weight, bias, conv, name));
        return layers_->convs.size() - 1;
    };
    const auto add_block = [&](const std::string& name, int in, int out) {
        Layers::Step step{Layers::Step::Kind::res_block,
                          add_conv(name + ".conv1.conv", in, out, true, ChannelPlacement::plain()),
                          -1, name};
        add_conv(name + ".conv2.conv", out, out, true, ChannelPlacement::plain());
        if (in != out) {
            const auto [weight, bias] = weight_of(name + ".nin_shortcut.conv", out, in, 1);
            const std::int64_t shape[] = {out, in, 1};
            layers::Conv1d::Options shortcut;
            shortcut.weight_dtype = DType::f16;
            layers_->shortcuts.push_back(std::make_unique<layers::Conv1d>(
                gpu, *products_,
                TensorView::dense(weight.dtype, shape, weight.address, weight.host), &bias,
                shortcut, name + ".nin_shortcut"));
            step.shortcut = static_cast<int>(layers_->shortcuts.size() - 1);
        }
        layers_->steps.push_back(std::move(step));
    };

    int channels = config.base_channels;
    add_conv("conv_in.conv", config.in_channels, channels, false, ChannelPlacement::plain());
    for (int level = 0; level < config.levels(); ++level) {
        const int out =
            config.base_channels * config.channel_multipliers[static_cast<std::size_t>(level)];
        const std::string prefix = "down." + std::to_string(level);
        for (int block = 0; block < config.res_blocks; ++block) {
            add_block(prefix + ".block." + std::to_string(block), channels, out);
            channels = out;
        }
        if (level + 1 < config.levels()) {
            // Stride 2 with two rows of zeros before and none after in time, none before and one
            // after in mel: output (t, f) reads rows 2t - 2 to 2t and columns 2f to 2f + 2, which
            // is the causal stride-1 convolution's output (2t, 2f + 1).
            const std::string name = prefix + ".downsample.conv";
            layers_->steps.push_back(
                {Layers::Step::Kind::downsample,
                 add_conv(name, channels, channels, false, ChannelPlacement::subsample(2, 2, 0, 1)),
                 -1, prefix + ".downsample"});
        }
    }
    add_block("mid.block_1", channels, channels);
    add_block("mid.block_2", channels, channels);
    require(channels == config.top_channels(), "the encoder's levels end at " +
                                                   std::to_string(channels) + " channels, not " +
                                                   std::to_string(config.top_channels()));
    add_conv("conv_out.conv", channels, 2 * config.latent_channels, true, ChannelPlacement::plain(),
             config.latent_channels);

    const std::vector<std::string> unexpected =
        runtime::unused_tensors(file, std::string(kEncoder), used);
    require(unexpected.empty(), file.path().string() + " has " + std::to_string(unexpected.size()) +
                                    " encoder tensors this encoder does not use, such as " +
                                    (unexpected.empty() ? std::string() : unexpected.front()));

    const kernels::MelScale scale = config.mel_scale();
    filterbank_ = gpu.new_buffer(
        static_cast<std::size_t>(scale.mels) * static_cast<std::size_t>(scale.bins()) * 4,
        Storage::gpu_only, Residency::weights, "mel filterbank");
    runtime::CommandBuffer commands = gpu.begin("prepare audio encoder weights");
    for (const auto& [source, destination] : copies) {
        kernels::encode_map(kernels_->winograd.values, commands, source, destination);
    }
    kernels::encode_mel_filterbank(
        *spectrogram_, commands, scale,
        runtime::view(filterbank_, DType::f32, {scale.mels, scale.bins()}));
    memory_.filters += filterbank_.size();
    for (const auto& conv : layers_->convs) {
        conv->prepare(commands);
        memory_.filters += conv->resident_bytes();
    }
    for (const auto& shortcut : layers_->shortcuts) {
        shortcut->prepare(commands);
        memory_.filters += shortcut->weight_bytes();
    }
    gpu.wait(gpu.commit(commands));
    // The shortcuts' product pipelines at once, before any encode.
    runtime::run_concurrently(pipeline_builds(*products_, config));
}

AudioEncoder::~AudioEncoder() = default;

AudioEncoder::Plan AudioEncoder::plan(std::int64_t mel_frames, std::size_t front_bytes) {
    Plan plan;
    plan.input = {1, mel_frames, config_.mel_bins, config_.in_channels};
    const auto& convs = layers_->convs;
    std::int64_t slot_elements = plan.input.elements();
    std::size_t transformed = 0, product = 0, normalized = 0, filters = 0;
    const auto through = [&](const WinogradConv3d& conv, const VolumeShape& in) {
        const WinogradConv3d::Bands bands = conv.bands(in, options_.band_budget);
        plan.band_rows.push_back(bands.rows);
        transformed = std::max(transformed, bands.transformed_bytes);
        product = std::max(product, bands.product_bytes);
        normalized = std::max(normalized, conv.normalized_bytes(in, bands.rows));
        filters = std::max(filters, conv.filter_scratch_bytes());
        const VolumeShape out = conv.output_shape(in);
        slot_elements = std::max({slot_elements, in.elements(), out.elements()});
        return out;
    };
    VolumeShape x = through(*convs.front(), plan.input);
    for (const Layers::Step& step : layers_->steps) {
        x = step.kind == Layers::Step::Kind::res_block
                ? through(*convs[step.conv + 1], through(*convs[step.conv], x))
                : through(*convs[step.conv], x);
    }
    plan.means_shape = through(*convs.back(), x);

    const std::size_t slot_bytes =
        std::max({static_cast<std::size_t>(slot_elements) * 2, front_bytes, std::size_t{16}});
    const auto make = [&](std::size_t bytes, const char* label) {
        return gpu_.new_buffer(std::max<std::size_t>(bytes, 16), Storage::gpu_only,
                               Residency::activations, label);
    };
    plan.slots = {make(slot_bytes, "audio encoder slot 0"),
                  make(slot_bytes, "audio encoder slot 1"),
                  make(slot_bytes, "audio encoder slot 2")};
    plan.scratch.transformed = make(transformed, "audio encoder Winograd input band");
    plan.scratch.product = make(product, "audio encoder Winograd product band");
    plan.scratch.normalized = make(normalized, "audio encoder normalized band rows");
    if (filters > 0) {
        plan.scratch.filters = make(filters, "audio encoder filter slab");
    }
    const auto means_bytes = static_cast<std::size_t>(plan.means_shape.elements()) * 4;
    plan.means = make(means_bytes, "audio encoder means");
    memory_.activations = 3 * slot_bytes + means_bytes;
    memory_.scratch = transformed + product + normalized + filters;
    return plan;
}

void AudioEncoder::run_layers(const Plan& plan, const TensorView& latent) {
    const auto& convs = layers_->convs;
    const auto view = [&](const Buffer& slot, const VolumeShape& shape) {
        return runtime::view(slot, DType::f16, shape.extents());
    };
    const auto& slots = plan.slots;
    std::size_t band = 0;
    VolumeShape x = convs.front()->output_shape(plan.input);
    int x_slot = 1;
    {
        runtime::CommandBuffer commands = gpu_.begin("audio encode: conv_in");
        convs.front()->encode(commands, view(slots[0], plan.input), view(slots[1], x), nullptr,
                              plan.scratch, plan.band_rows[band++]);
        gpu_.commit(commands);
    }
    for (const Layers::Step& step : layers_->steps) {
        const WinogradConv3d& first = *convs[step.conv];
        runtime::CommandBuffer commands = gpu_.begin("audio encode: " + step.label);
        if (step.kind == Layers::Step::Kind::downsample) {
            // Into the next slot, not in place: a band reads input rows that the outputs of the
            // bands before it would have overwritten.
            const VolumeShape y = first.output_shape(x);
            const int y_slot = (x_slot + 1) % 3;
            first.encode(commands, view(slots[x_slot], x), view(slots[y_slot], y), nullptr,
                         plan.scratch, plan.band_rows[band++]);
            x = y;
            x_slot = y_slot;
        } else {
            const WinogradConv3d& second = *convs[step.conv + 1];
            const VolumeShape h = first.output_shape(x);
            const int h_slot = (x_slot + 1) % 3;
            const TensorView x_view = view(slots[x_slot], x);
            const TensorView h_view = view(slots[h_slot], h);
            first.encode(commands, x_view, h_view, nullptr, plan.scratch, plan.band_rows[band++]);
            if (step.shortcut >= 0) {
                // The shortcut of x into the third slot, then conv2 adds it into x's slot, which
                // nothing reads any more.
                const layers::Conv1d& shortcut =
                    *layers_->shortcuts[static_cast<std::size_t>(step.shortcut)];
                const int s_slot = (x_slot + 2) % 3;
                const TensorView s_view = view(slots[s_slot], h);
                layers::LayerOutput out;
                out.output = runtime::Signal{DType::f16, x.height * x.width, h.channels,
                                             0,          s_view.address,     nullptr};
                shortcut.encode(*products_, commands,
                                runtime::Signal{DType::f16, x.height * x.width, x.channels, 0,
                                                x_view.address, nullptr},
                                out);
                second.encode(commands, h_view, view(slots[x_slot], h), &s_view, plan.scratch,
                              plan.band_rows[band++]);
            } else {
                second.encode(commands, h_view, x_view, &x_view, plan.scratch,
                              plan.band_rows[band++]);
            }
            x = h;
        }
        gpu_.commit(commands);
    }
    std::uint64_t last = 0;
    {
        runtime::CommandBuffer commands = gpu_.begin("audio encode: conv_out");
        const TensorView means = runtime::view(plan.means, DType::f32, plan.means_shape.extents());
        convs.back()->encode(commands, view(slots[x_slot], x), means, nullptr, plan.scratch,
                             plan.band_rows[band++]);
        encode_audio_latent_out(
            *kernels_, commands, means,
            runtime::view(statistics_, DType::f32, {2, config_.latent_features()}), latent);
        finite_->encode(commands, latent);
        last = gpu_.commit(commands);
    }
    gpu_.wait(last);
    if (finite_->first()) {
        throw Error("LTX audio encoder: the latent is not finite; the FP16 encoder overflowed");
    }
}

void AudioEncoder::encode(const TensorView& waveform, int sample_rate, const TensorView& latent,
                          const AudioFrontEndOutputs& front_end) {
    require(is_f32_dense(waveform, 2) && waveform.dim(0) > 0 &&
                (waveform.dim(1) == 1 || waveform.dim(1) == config_.in_channels),
            "the waveform must be dense F32 [frames, 1 or " + std::to_string(config_.in_channels) +
                " channels] with its channels interleaved, not " + waveform.describe());
    require(sample_rate > 0,
            "the sample rate must be positive, not " + std::to_string(sample_rate));
    const std::int64_t channels = waveform.dim(1);
    const bool resample = sample_rate != config_.sample_rate;
    const std::int64_t samples = config_.resampled_frames(waveform.dim(0), sample_rate);
    require(samples >= config_.min_samples(),
            "audio of " + std::to_string(waveform.dim(0)) + " frames at " +
                std::to_string(sample_rate) + " Hz is " + std::to_string(samples) + " samples at " +
                std::to_string(config_.sample_rate) + " Hz, fewer than the " +
                std::to_string(config_.min_samples()) +
                " the spectrogram's reflection at each end takes");
    const std::int64_t mel_frames = config_.mel_frames(samples);
    const std::int64_t latent_frames = config_.latent_frames(mel_frames);
    const std::int64_t features = config_.latent_features();
    require(kernels::is_f16_dense(latent, 2) && latent.dim(0) == latent_frames &&
                latent.dim(1) == features,
            "the latent must be dense F16 [" + std::to_string(latent_frames) + ", " +
                std::to_string(features) + "], not " + latent.describe());
    if (front_end.resampled != nullptr) {
        const TensorView& r = *front_end.resampled;
        require(is_f32_dense(r, 2) && r.dim(0) == samples && r.dim(1) == channels,
                "the resampled audio must be dense F32 [" + std::to_string(samples) + ", " +
                    std::to_string(channels) + "], not " + r.describe());
    }
    if (front_end.mel != nullptr) {
        const TensorView& m = *front_end.mel;
        require(is_f32_dense(m, 3) && m.dim(0) == mel_frames && m.dim(1) == config_.mel_bins &&
                    m.dim(2) == config_.in_channels,
                "the log-mel must be dense F32 [" + std::to_string(mel_frames) + ", " +
                    std::to_string(config_.mel_bins) + ", " + std::to_string(config_.in_channels) +
                    "], not " + m.describe());
    }
    const std::size_t front_bytes = resample && front_end.resampled == nullptr
                                        ? static_cast<std::size_t>(kernels::checked_product(
                                              {samples, channels, 4}, "resampled audio bytes"))
                                        : 0;
    const Plan p = plan(mel_frames, front_bytes);
    {
        runtime::CommandBuffer commands = gpu_.begin("audio encode: front end");
        TensorView audio = waveform;
        if (resample) {
            const TensorView target =
                front_end.resampled != nullptr
                    ? *front_end.resampled
                    : runtime::view(p.slots[2], DType::f32, {samples, channels});
            kernels::encode_resample(*spectrogram_, commands, waveform, sample_rate,
                                     config_.sample_rate, target, config_.resampling);
            audio = target;
        } else if (front_end.resampled != nullptr) {
            kernels::encode_map(kernels_->winograd.values, commands, waveform,
                                *front_end.resampled);
        }
        const kernels::MelScale scale = config_.mel_scale();
        const TensorView bank = runtime::view(filterbank_, DType::f32, {scale.mels, scale.bins()});
        if (front_end.mel != nullptr) {
            kernels::encode_log_mel(*spectrogram_, commands, audio, scale, bank, config_.hop,
                                    config_.log_floor, *front_end.mel);
        }
        kernels::encode_log_mel(*spectrogram_, commands, audio, scale, bank, config_.hop,
                                config_.log_floor,
                                runtime::view(p.slots[0], DType::f16,
                                              {mel_frames, config_.mel_bins, config_.in_channels}));
        gpu_.commit(commands);
    }
    run_layers(p, latent);
}

void AudioEncoder::encode_mel(const TensorView& mel, const TensorView& latent) {
    require((mel.dtype == DType::f32 || mel.dtype == DType::f16 || mel.dtype == DType::bf16) &&
                mel.rank == 3 && mel.is_dense() && mel.address != 0 &&
                mel.address % runtime::dtype_size(mel.dtype) == 0 && mel.dim(0) > 0 &&
                mel.dim(1) == config_.mel_bins && mel.dim(2) == config_.in_channels,
            "the log-mel must be dense F32, F16 or BF16 [T, " + std::to_string(config_.mel_bins) +
                ", " + std::to_string(config_.in_channels) + "], not " + mel.describe());
    const std::int64_t mel_frames = mel.dim(0);
    const std::int64_t latent_frames = config_.latent_frames(mel_frames);
    const std::int64_t features = config_.latent_features();
    require(kernels::is_f16_dense(latent, 2) && latent.dim(0) == latent_frames &&
                latent.dim(1) == features,
            "the latent must be dense F16 [" + std::to_string(latent_frames) + ", " +
                std::to_string(features) + "], not " + latent.describe());
    const Plan p = plan(mel_frames, 0);
    {
        runtime::CommandBuffer commands = gpu_.begin("audio encode: given mel");
        kernels::encode_map(kernels_->winograd.values, commands, mel,
                            runtime::view(p.slots[0], DType::f16,
                                          {mel_frames, config_.mel_bins, config_.in_channels}));
        gpu_.commit(commands);
    }
    run_layers(p, latent);
}

}  // namespace kinomtl::ltx2
