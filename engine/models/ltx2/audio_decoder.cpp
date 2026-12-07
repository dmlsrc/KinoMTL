#include "engine/models/ltx2/audio_decoder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>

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

constexpr Require require("LTX audio decoder: ");

}  // namespace

AudioDecoderConfig AudioDecoderConfig::ltx() { return {}; }

std::vector<std::function<void()>> AudioDecoder::pipeline_builds(
    const kernels::ProductKernels& kernels, const AudioDecoderConfig& config) {
    // A block that changes the channels adds its input through a 1x1 shortcut convolution, FP16
    // weights with a bias, from FP16 rows into FP16 rows; the blocks start at the bottleneck, the
    // last multiplier's width.
    const std::vector<int>& m = config.channel_multipliers;
    if (std::ranges::all_of(m, [&](int multiplier) { return multiplier == m.back(); })) {
        return {};
    }
    return {[&kernels] {
        layers::LayerOutput out;
        out.output.dtype = DType::f16;
        (void)layers::Conv1d::build_for(kernels, DType::f16, true, DType::f16, out);
    }};
}

int AudioDecoderConfig::bottleneck_channels() const {
    return base_channels * channel_multipliers.back();
}

int AudioDecoderConfig::mel_bins() const { return latent_bins << (levels() - 1); }

std::int64_t AudioDecoderConfig::mel_frames(std::int64_t latent_frames) const {
    std::int64_t frames = latent_frames;
    for (int level = 1; level < levels(); ++level) {
        frames = 2 * frames - 1;
    }
    return frames;
}

// The decoder as a fixed sequence: conv_in, then steps (residual blocks and upsamplers), then
// conv_out. A residual block's shortcut, when its width changes, is a 1x1 product.
struct AudioDecoder::Layers {
    struct Step {
        enum class Kind { res_block, upsample };
        Kind kind;
        std::size_t conv;   // a block's conv1 (conv2 follows), or the upsampler
        int shortcut = -1;  // a block's 1x1 shortcut, or -1
    };
    std::vector<std::unique_ptr<WinogradConv3d>> convs;  // conv_in first, conv_out last
    std::vector<std::unique_ptr<layers::Conv1d>> shortcuts;
    std::vector<Step> steps;
    std::vector<Buffer> derived;  // the upsamplers' phase filters and biases
};

AudioDecoder::AudioDecoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                           const AudioDecoderConfig& config, const Options& options)
    : gpu_(gpu), config_(config), options_(options), layers_(std::make_unique<Layers>()) {
    require(config.latent_channels > 0 && config.base_channels > 0 && config.out_channels > 0 &&
                config.levels() > 0 && config.res_blocks >= 0 && config.latent_bins > 0,
            "the decoder configuration is empty");
    const std::string decoder = "audio_vae.decoder.";
    const std::string statistics = "audio_vae.per_channel_statistics.";
    require(
        file.find(decoder + "conv_in.conv.weight") != nullptr,
        file.path().string() + " has no audio VAE decoder (no " + decoder + "conv_in.conv.weight)");
    require(file.find(statistics + "mean-of-means") != nullptr,
            file.path().string() + " has no audio latent statistics");
    windows_ = std::make_unique<runtime::FileWindows>(
        gpu, file, Residency::weights, [&](const runtime::TensorInfo& tensor) {
            return tensor.name.starts_with(decoder) || tensor.name.starts_with(statistics);
        });
    memory_.mapped += windows_->mapped_bytes();
    kernels_ = std::make_unique<VaeKernels>(gpu);
    finite_ = std::make_unique<kernels::FiniteCheck>(gpu, kernels_->winograd.values);
    products_ = std::make_unique<kernels::ProductKernels>(gpu);

    // What the GPU copies into F32 as the weights are prepared: a view into a new buffer, each
    // destination row from the source row `rows` names, or from the same row without a table.
    struct Copy {
        TensorView source;
        TensorView destination;
        std::vector<std::uint32_t> rows;
    };
    std::vector<Copy> copies;
    // Each upsampler's weight and the phase filters the GPU derives from it as they are prepared.
    std::vector<std::pair<TensorView, TensorView>> phase_filters;

    // The patchified statistics, one per (channel, latent bin) feature: stds, then means.
    {
        const std::int64_t features =
            static_cast<std::int64_t>(config.latent_channels) * config.latent_bins;
        statistics_ =
            gpu.new_buffer(2 * static_cast<std::size_t>(features) * sizeof(float), Storage::shared,
                           Residency::weights, "audio latent statistics");
        std::size_t offset = 0;
        for (const char* name : {"std-of-means", "mean-of-means"}) {
            const TensorView view = windows_->view(statistics + name);
            require(view.rank == 1 && view.dim(0) == features, statistics + name + " is " +
                                                                   view.describe() + ", not [" +
                                                                   std::to_string(features) + "]");
            copies.push_back(
                {view, runtime::view(statistics_, DType::f32, {features}, offset), {}});
            offset += static_cast<std::size_t>(features) * sizeof(float);
        }
    }

    std::set<std::string> used;
    const auto weight_of = [&](const std::string& key, int out, int in, int size) {
        const TensorView weight = windows_->view(decoder + key + ".weight");
        require(weight.rank == 4 && weight.dim(0) == out && weight.dim(1) == in &&
                    weight.dim(2) == size && weight.dim(3) == size,
                decoder + key + ".weight is " + weight.describe() + ", not [" +
                    std::to_string(out) + ", " + std::to_string(in) + ", " + std::to_string(size) +
                    ", " + std::to_string(size) + "]");
        used.insert(decoder + key + ".weight");
        used.insert(decoder + key + ".bias");
        return weight;
    };
    const std::optional<float> eps = config.pixel_norm_eps;
    const auto add_conv = [&](const std::string& key, int in, int out, bool normalize) {
        const TensorView weight = weight_of(key, out, in, 3);
        const TensorView bias = windows_->view(decoder + key + ".bias");
        layers_->convs.push_back(std::make_unique<WinogradConv3d>(
            gpu, kernels_->winograd, weight, bias,
            WinogradConv3d::Options{ChannelPlacement::plain(), 0, false,
                                    normalize ? eps : std::nullopt, true},
            key));
        return layers_->convs.size() - 1;
    };
    const auto add_block = [&](const std::string& key, int in, int out) {
        Layers::Step step{Layers::Step::Kind::res_block,
                          add_conv(key + ".conv1.conv", in, out, true)};
        add_conv(key + ".conv2.conv", out, out, true);
        if (in != out) {
            const TensorView weight = weight_of(key + ".nin_shortcut.conv", out, in, 1);
            const TensorView bias = windows_->view(decoder + key + ".nin_shortcut.conv.bias");
            const std::int64_t shape[] = {out, in, 1};
            const TensorView as_1d =
                TensorView::dense(weight.dtype, shape, weight.address, weight.host);
            layers::Conv1d::Options shortcut;
            shortcut.weight_dtype = DType::f16;
            layers_->shortcuts.push_back(std::make_unique<layers::Conv1d>(
                gpu, *products_, as_1d, &bias, shortcut, key + ".nin_shortcut"));
            step.shortcut = static_cast<int>(layers_->shortcuts.size() - 1);
        }
        layers_->steps.push_back(step);
    };
    // An upsampler: its weight's four phase filters on the input grid, in F32, and its bias for
    // each phase, placed by depth-to-space with the first row dropped.
    const auto add_upsample = [&](const std::string& key, int channels) {
        const TensorView weight = weight_of(key, channels, channels, 3);
        const TensorView bias = windows_->view(decoder + key + ".bias");
        require(bias.rank == 1 && bias.dim(0) == channels, decoder + key + ".bias is " +
                                                               bias.describe() + ", not [" +
                                                               std::to_string(channels) + "]");
        Buffer phase_buffer = gpu.new_buffer(36 * static_cast<std::size_t>(channels) *
                                                 static_cast<std::size_t>(channels) * sizeof(float),
                                             Storage::shared, Residency::weights, key + " phases");
        phase_filters.emplace_back(
            weight, runtime::view(phase_buffer, DType::f32, {4 * channels, channels, 3, 3}));
        // Output channel o * 4 + phase takes channel o's bias.
        Buffer bias_buffer =
            gpu.new_buffer(4 * static_cast<std::size_t>(channels) * sizeof(float), Storage::shared,
                           Residency::weights, key + " phase bias");
        std::vector<std::uint32_t> phase_rows(4 * static_cast<std::size_t>(channels));
        for (std::size_t row = 0; row < phase_rows.size(); ++row) {
            phase_rows[row] = static_cast<std::uint32_t>(row / 4);
        }
        const std::int64_t given[] = {channels, 1};
        copies.push_back({TensorView::dense(bias.dtype, given, bias.address, bias.host),
                          runtime::view(bias_buffer, DType::f32, {4 * channels, 1}),
                          std::move(phase_rows)});
        layers_->convs.push_back(std::make_unique<WinogradConv3d>(
            gpu, kernels_->winograd,
            runtime::view(phase_buffer, DType::f32, {4 * channels, channels, 3, 3}),
            runtime::view(bias_buffer, DType::f32, {4 * channels}),
            WinogradConv3d::Options{ChannelPlacement::depth_to_space(1, 2, 2, 1), 0, false,
                                    std::nullopt, true},
            key));
        layers_->derived.push_back(std::move(phase_buffer));
        layers_->derived.push_back(std::move(bias_buffer));
        layers_->steps.push_back({Layers::Step::Kind::upsample, layers_->convs.size() - 1, -1});
    };

    int channels = config.bottleneck_channels();
    add_conv("conv_in.conv", config.latent_channels, channels, false);
    add_block("mid.block_1", channels, channels);
    add_block("mid.block_2", channels, channels);
    for (int level = config.levels() - 1; level >= 0; --level) {
        const int out =
            config.base_channels * config.channel_multipliers[static_cast<std::size_t>(level)];
        const std::string prefix = "up." + std::to_string(level);
        for (int block = 0; block <= config.res_blocks; ++block) {
            add_block(prefix + ".block." + std::to_string(block), channels, out);
            channels = out;
        }
        if (level != 0) {
            add_upsample(prefix + ".upsample.conv.conv", channels);
        }
    }
    require(channels == config.base_channels, "the decoder's levels end at " +
                                                  std::to_string(channels) + " channels, not " +
                                                  std::to_string(config.base_channels));
    add_conv("conv_out.conv", channels, config.out_channels, true);

    const std::vector<std::string> unexpected = runtime::unused_tensors(file, decoder, used);
    require(unexpected.empty(), file.path().string() + " has " + std::to_string(unexpected.size()) +
                                    " decoder tensors this decoder does not use, such as " +
                                    (unexpected.empty() ? std::string() : unexpected.front()));

    // The copies and phase filters first: the upsamplers' prepare() reads what they write.
    runtime::CommandBuffer commands = gpu.begin("prepare audio decoder weights");
    for (const Copy& copy : copies) {
        kernels::encode_map(kernels_->winograd.values, commands, copy.source, copy.destination, {},
                            copy.rows);
    }
    for (const auto& [weight, phases] : phase_filters) {
        encode_causal_upsample_phases(*kernels_, commands, weight, phases);
    }
    for (const auto& conv : layers_->convs) {
        conv->prepare(commands);
        memory_.filters += conv->resident_bytes();
    }
    for (const auto& shortcut : layers_->shortcuts) {
        shortcut->prepare(commands);
        memory_.filters += shortcut->weight_bytes();
    }
    gpu.wait(gpu.commit(commands));
    // The shortcuts' product pipelines at once, before any decode.
    runtime::run_concurrently(pipeline_builds(*products_, config));
}

AudioDecoder::~AudioDecoder() = default;

void AudioDecoder::decode(const TensorView& latent, const TensorView& mel) {
    require(readable_audio_latent(latent) && latent.dim(0) == config_.latent_channels &&
                latent.dim(1) > 0 && latent.dim(2) == config_.latent_bins,
            "the latent must be [" + std::to_string(config_.latent_channels) + ", T, " +
                std::to_string(config_.latent_bins) + "], dense or token-major, not " +
                latent.describe());
    const std::int64_t frames = latent.dim(1);
    const VolumeShape mel_shape{1, config_.mel_frames(frames), config_.mel_bins(),
                                config_.out_channels};
    require(kernels::is_f16_dense(mel, 4) && mel.dim(0) == 1 && mel.dim(1) == mel_shape.height &&
                mel.dim(2) == mel_shape.width && mel.dim(3) == mel_shape.channels,
            "the mel must be dense F16 " + mel_shape.describe() + ", not " + mel.describe());

    // Every activation's shape, and the largest scratch any convolution needs for it.
    const auto& convs = layers_->convs;
    const VolumeShape input{1, frames, config_.latent_bins, config_.latent_channels};
    std::int64_t slot_elements = 0;
    std::size_t transformed = 0, product = 0, normalized = 0;
    const auto through = [&](const WinogradConv3d& conv, const VolumeShape& in) {
        const WinogradConv3d::Bands bands = conv.bands(in, options_.band_budget);
        transformed = std::max(transformed, bands.transformed_bytes);
        product = std::max(product, bands.product_bytes);
        normalized = std::max(normalized, conv.normalized_bytes(in, bands.rows));
        const VolumeShape out = conv.output_shape(in);
        slot_elements = std::max({slot_elements, in.elements(), out.elements()});
        return out;
    };
    VolumeShape x = through(*convs.front(), input);
    for (const Layers::Step& step : layers_->steps) {
        if (step.kind == Layers::Step::Kind::res_block) {
            x = through(*convs[step.conv + 1], through(*convs[step.conv], x));
        } else {
            x = through(*convs[step.conv], x);
        }
    }
    require(through(*convs.back(), x) == mel_shape,
            "the decoder's output shape is not " + mel_shape.describe());

    const auto slot_bytes = static_cast<std::size_t>(slot_elements) * 2;
    std::array<Buffer, 3> slots = {
        gpu_.new_buffer(slot_bytes, Storage::gpu_only, Residency::activations, "audio slot 0"),
        gpu_.new_buffer(slot_bytes, Storage::gpu_only, Residency::activations, "audio slot 1"),
        gpu_.new_buffer(slot_bytes, Storage::gpu_only, Residency::activations, "audio slot 2")};
    kernels::WinogradScratch scratch;
    scratch.transformed = gpu_.new_buffer(transformed, Storage::gpu_only, Residency::activations,
                                          "audio Winograd input band");
    scratch.product = gpu_.new_buffer(product, Storage::gpu_only, Residency::activations,
                                      "audio Winograd product band");
    scratch.normalized = gpu_.new_buffer(normalized, Storage::gpu_only, Residency::activations,
                                         "audio normalized band rows");
    memory_.activations = 3 * slot_bytes;
    memory_.scratch = transformed + product + normalized;

    const auto view = [&](const Buffer& slot, const VolumeShape& shape) {
        return runtime::view(slot, DType::f16, shape.extents());
    };
    const auto rows_of = [&](const WinogradConv3d& conv, const VolumeShape& in) {
        return conv.bands(in, options_.band_budget).rows;
    };
    int x_slot = 1;
    std::uint64_t last = 0;
    {
        runtime::CommandBuffer commands = gpu_.begin("audio decode: conv_in");
        encode_audio_latent_in(
            *kernels_, commands, latent,
            runtime::view(
                statistics_, DType::f32,
                {2, static_cast<std::int64_t>(config_.latent_channels) * config_.latent_bins}),
            view(slots[0], input));
        x = convs.front()->output_shape(input);
        convs.front()->encode(commands, view(slots[0], input), view(slots[1], x), nullptr, scratch,
                              rows_of(*convs.front(), input));
        last = gpu_.commit(commands);
    }
    for (const Layers::Step& step : layers_->steps) {
        const WinogradConv3d& first = *convs[step.conv];
        runtime::CommandBuffer commands = gpu_.begin("audio decode: " + first.label());
        if (step.kind == Layers::Step::Kind::upsample) {
            const VolumeShape y = first.output_shape(x);
            first.encode(commands, view(slots[x_slot], x), view(slots[(x_slot + 1) % 3], y),
                         nullptr, scratch, rows_of(first, x));
            x = y;
            x_slot = (x_slot + 1) % 3;
        } else {
            const WinogradConv3d& second = *convs[step.conv + 1];
            const VolumeShape h = first.output_shape(x);
            const int h_slot = (x_slot + 1) % 3;
            const TensorView x_view = view(slots[x_slot], x);
            const TensorView h_view = view(slots[h_slot], h);
            first.encode(commands, x_view, h_view, nullptr, scratch, rows_of(first, x));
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
                const TensorView y_view = view(slots[x_slot], h);
                second.encode(commands, h_view, y_view, &s_view, scratch, rows_of(second, h));
            } else {
                second.encode(commands, h_view, x_view, &x_view, scratch, rows_of(second, h));
            }
            x = h;
        }
        last = gpu_.commit(commands);
    }
    {
        runtime::CommandBuffer commands = gpu_.begin("audio decode: conv_out");
        convs.back()->encode(commands, view(slots[x_slot], x), mel, nullptr, scratch,
                             rows_of(*convs.back(), x));
        finite_->encode(commands, mel);
        last = gpu_.commit(commands);
    }
    gpu_.wait(last);
    if (finite_->first()) {
        throw Error("LTX audio decoder: the mel is not finite; the FP16 decoder overflowed");
    }
}

}  // namespace kinomtl::ltx2
