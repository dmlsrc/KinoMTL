#include "engine/models/ltx2/spatial_upscaler.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "engine/models/ltx2/video_decoding.hpp"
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

// Layers whose transformed filters would take at least this many bytes rebuild them per call, in
// slabs, as the conv video decoder does: every convolution at the middle width.
constexpr std::size_t kTransientFilterBytes = std::size_t{384} << 20;
constexpr int kTransientSlab = 512;

constexpr Require require("LTX spatial upscaler: ");

const runtime::TensorInfo& tensor_info(const runtime::SafetensorsFile& file,
                                       const std::string& name) {
    const runtime::TensorInfo* info = file.find(name);
    require(info != nullptr, file.path().string() + " has no tensor " + name);
    return *info;
}

int count_blocks(const runtime::SafetensorsFile& file, const std::string& prefix) {
    int count = 0;
    while (file.find(prefix + std::to_string(count) + ".conv1.weight") != nullptr) {
        ++count;
    }
    return count;
}

}  // namespace

SpatialUpscalerConfig SpatialUpscalerConfig::of(const runtime::SafetensorsFile& file) {
    SpatialUpscalerConfig config;
    const runtime::TensorInfo& initial = tensor_info(file, "initial_conv.weight");
    require(initial.shape.size() == 5 && initial.shape[2] == 3 && initial.shape[3] == 3 &&
                initial.shape[4] == 3,
            "initial_conv.weight must be [mid, latent, 3, 3, 3]");
    config.mid_channels = static_cast<int>(initial.shape[0]);
    config.latent_channels = static_cast<int>(initial.shape[1]);
    const runtime::TensorInfo& upsampler = tensor_info(file, "upsampler.0.weight");
    require(upsampler.shape ==
                std::vector<std::int64_t>{4 * config.mid_channels, config.mid_channels, 3, 3},
            "upsampler.0.weight must be [4 mid, mid, 3, 3], a 2x spatial upsampler of each frame");
    config.blocks_per_stage = count_blocks(file, "res_blocks.");
    require(config.blocks_per_stage > 0 &&
                count_blocks(file, "post_upsample_res_blocks.") == config.blocks_per_stage,
            "the residual blocks before and after the upsampler must be as many");
    require(config.mid_channels % config.groups == 0,
            std::to_string(config.mid_channels) + " middle channels do not split into " +
                std::to_string(config.groups) + " groups");
    return config;
}

struct SpatialUpscaler::Layers {
    struct Norm {
        Buffer gamma;  // F32 [mid]
        Buffer beta;
    };
    struct Block {
        std::unique_ptr<WinogradConv3d> conv1, conv2;
        Norm norm1, norm2;
    };
    std::unique_ptr<WinogradConv3d> initial, upsampler, final;
    Norm initial_norm;
    std::vector<Block> before, after;
};

SpatialUpscaler::SpatialUpscaler(runtime::Gpu& gpu, const runtime::SafetensorsFile& upscaler,
                                 const runtime::SafetensorsFile& vae, const Options& options)
    : gpu_(gpu),
      config_(SpatialUpscalerConfig::of(upscaler)),
      options_(options),
      layers_(std::make_unique<Layers>()) {
    const int latent = config_.latent_channels;
    const int mid = config_.mid_channels;
    windows_ = std::make_unique<runtime::FileWindows>(gpu, upscaler, Residency::weights);
    memory_.mapped += windows_->mapped_bytes();
    kernels_ = std::make_unique<VaeKernels>(gpu);
    finite_ = std::make_unique<kernels::FiniteCheck>(gpu, kernels_->winograd.values);
    norms_ = std::make_unique<kernels::GroupNormKernels>(gpu);

    std::set<std::string> used;
    const auto conv = [&](const std::string& key, int in, int out, bool frames_alone,
                          ChannelPlacement placement) {
        const TensorView weight = windows_->view(key + ".weight");
        const TensorView bias = windows_->view(key + ".bias");
        const bool shaped = frames_alone ? weight.rank == 4 : weight.rank == 5;
        require(shaped && weight.dim(0) == out && weight.dim(1) == in && bias.rank == 1 &&
                    bias.dim(0) == out,
                key + " is " + weight.describe() + " and " + bias.describe() + ", not a " +
                    std::string(frames_alone ? "3x3" : "3x3x3") + " convolution from " +
                    std::to_string(in) + " to " + std::to_string(out) + " channels");
        used.insert(key + ".weight");
        used.insert(key + ".bias");
        const std::size_t filter_bytes = std::size_t{128} * static_cast<std::size_t>(in) *
                                         static_cast<std::size_t>(out) * (frames_alone ? 1 : 3);
        WinogradConv3d::Options conv_options;
        conv_options.placement = placement;
        conv_options.filter_slab = filter_bytes >= kTransientFilterBytes ? kTransientSlab : 0;
        conv_options.zero_time_edges = true;
        return std::make_unique<WinogradConv3d>(gpu, kernels_->winograd, weight, bias, conv_options,
                                                key);
    };
    // Each norm's weight and bias, copied into F32 on the GPU as the weights are prepared.
    std::vector<std::pair<TensorView, TensorView>> norm_copies;
    const auto norm = [&](const std::string& key) {
        Layers::Norm out;
        for (const auto& [name, buffer] :
             {std::pair{".weight", &out.gamma}, std::pair{".bias", &out.beta}}) {
            const TensorView view = windows_->view(key + name);
            require(view.rank == 1 && view.dim(0) == mid,
                    key + name + " is " + view.describe() + ", not [" + std::to_string(mid) + "]");
            used.insert(key + name);
            *buffer = gpu.new_buffer(static_cast<std::size_t>(mid) * sizeof(float), Storage::shared,
                                     Residency::weights, key + name);
            norm_copies.emplace_back(view, runtime::view(*buffer, DType::f32, {mid}));
        }
        return out;
    };
    const auto blocks = [&](const std::string& prefix) {
        std::vector<Layers::Block> out;
        for (int index = 0; index < config_.blocks_per_stage; ++index) {
            const std::string key = prefix + std::to_string(index) + ".";
            out.push_back({conv(key + "conv1", mid, mid, false, ChannelPlacement::plain()),
                           conv(key + "conv2", mid, mid, false, ChannelPlacement::plain()),
                           norm(key + "norm1"), norm(key + "norm2")});
        }
        return out;
    };
    layers_->initial = conv("initial_conv", latent, mid, false, ChannelPlacement::plain());
    layers_->initial_norm = norm("initial_norm");
    layers_->before = blocks("res_blocks.");
    // Each frame's 3x3 convolution to four times the width, then a pixel shuffle: output channel
    // c * 4 + 2 dh + dw lands at row 2 y + dh, column 2 x + dw, channel c, as depth-to-space
    // (1, 2, 2) places it.
    layers_->upsampler =
        conv("upsampler.0", mid, 4 * mid, true, ChannelPlacement::depth_to_space(1, 2, 2));
    layers_->after = blocks("post_upsample_res_blocks.");
    layers_->final = conv("final_conv", mid, latent, false, ChannelPlacement::plain());

    const std::vector<std::string> unexpected = runtime::unused_tensors(upscaler, "", used);
    require(unexpected.empty(), upscaler.path().string() + " has " +
                                    std::to_string(unexpected.size()) +
                                    " tensors this upscaler does not use, such as " +
                                    (unexpected.empty() ? std::string() : unexpected.front()));

    runtime::CommandBuffer commands = gpu.begin("prepare spatial upscaler weights");
    statistics_ = latent_statistics(gpu, kernels_->winograd.values, commands, vae, latent);
    for (const auto& [source, destination] : norm_copies) {
        kernels::encode_map(kernels_->winograd.values, commands, source, destination);
    }
    for (const WinogradConv3d* layer :
         {layers_->initial.get(), layers_->upsampler.get(), layers_->final.get()}) {
        layer->prepare(commands);
        memory_.filters += layer->resident_bytes();
    }
    for (const std::vector<Layers::Block>* stage : {&layers_->before, &layers_->after}) {
        for (const Layers::Block& block : *stage) {
            block.conv1->prepare(commands);
            block.conv2->prepare(commands);
            memory_.filters += block.conv1->resident_bytes() + block.conv2->resident_bytes();
        }
    }
    gpu.wait(gpu.commit(commands));
}

SpatialUpscaler::~SpatialUpscaler() = default;

void SpatialUpscaler::upscale(const TensorView& latent, std::int64_t frames, std::int64_t height,
                              std::int64_t width, const TensorView& output) {
    const int c = config_.latent_channels;
    const int mid = config_.mid_channels;
    require(frames > 0 && height > 0 && width > 0, "an empty latent");
    require(latent.dtype == DType::f16 && latent.rank == 2 && latent.is_dense() &&
                latent.dim(0) == frames * height * width && latent.dim(1) == c,
            "the latent must be dense F16 [" + std::to_string(frames * height * width) + ", " +
                std::to_string(c) + "], not " + latent.describe());
    const VolumeShape in{frames, height, width, c};
    const VolumeShape low{frames, height, width, mid};
    const VolumeShape high{frames, 2 * height, 2 * width, mid};
    const VolumeShape result{frames, 2 * height, 2 * width, c};
    require(output.dtype == DType::f16 && output.rank == 2 && output.is_dense() &&
                output.dim(0) == result.pixels() && output.dim(1) == c,
            "the output must be dense F16 [" + std::to_string(result.pixels()) + ", " +
                std::to_string(c) + "], not " + output.describe());

    // Scratch for the largest band and filter slab of any layer, and the norms' sums.
    kernels::WinogradScratch scratch;
    std::size_t transformed = 0, product = 0, filters = 0;
    const auto need = [&](const WinogradConv3d& layer, const VolumeShape& input) {
        const WinogradConv3d::Bands bands = layer.bands(input, options_.band_budget);
        transformed = std::max(transformed, bands.transformed_bytes);
        product = std::max(product, bands.product_bytes);
        filters = std::max(filters, layer.filter_scratch_bytes());
    };
    need(*layers_->initial, in);
    for (const Layers::Block& block : layers_->before) {
        need(*block.conv1, low);
        need(*block.conv2, low);
    }
    need(*layers_->upsampler, low);
    for (const Layers::Block& block : layers_->after) {
        need(*block.conv1, high);
        need(*block.conv2, high);
    }
    need(*layers_->final, high);
    scratch.transformed = gpu_.new_buffer(transformed, Storage::gpu_only, Residency::activations,
                                          "upscaler Winograd input band");
    scratch.product = gpu_.new_buffer(product, Storage::gpu_only, Residency::activations,
                                      "upscaler Winograd product band");
    if (filters > 0) {
        scratch.filters = gpu_.new_buffer(filters, Storage::gpu_only, Residency::activations,
                                          "upscaler Winograd filter slab");
    }
    const kernels::GroupNormScratch norm_scratch{
        gpu_.new_buffer(kernels::GroupNormKernels::partials_bytes(high.pixels(), config_.groups),
                        Storage::gpu_only, Residency::activations, "upscaler norm partials"),
        gpu_.new_buffer(kernels::GroupNormKernels::statistics_bytes(config_.groups),
                        Storage::gpu_only, Residency::activations, "upscaler norm statistics")};
    // Three slots at the full width and size: the residual stream and a block's two convolutions'
    // outputs; and the denormalized input.
    const auto slot_bytes = static_cast<std::size_t>(high.elements()) * 2;
    std::array<Buffer, 3> slots = {
        gpu_.new_buffer(slot_bytes, Storage::gpu_only, Residency::activations, "upscaler slot 0"),
        gpu_.new_buffer(slot_bytes, Storage::gpu_only, Residency::activations, "upscaler slot 1"),
        gpu_.new_buffer(slot_bytes, Storage::gpu_only, Residency::activations, "upscaler slot 2")};
    Buffer denormalized =
        gpu_.new_buffer(static_cast<std::size_t>(in.elements()) * 2, Storage::gpu_only,
                        Residency::activations, "upscaler input");
    memory_.activations = 3 * slot_bytes + denormalized.size();
    memory_.scratch = transformed + product + filters + norm_scratch.partials.size() +
                      norm_scratch.statistics.size();

    const TensorView statistics = runtime::view(statistics_, DType::f32, {2, c});
    const auto slot = [&](int index, const VolumeShape& shape) {
        return runtime::view(slots[index], DType::f16, shape.extents());
    };
    const auto convolve = [&](runtime::CommandBuffer& commands, const WinogradConv3d& layer,
                              const TensorView& input, const VolumeShape& shape,
                              const TensorView& out) {
        layer.encode(commands, input, out, nullptr, scratch,
                     layer.bands(shape, options_.band_budget).rows);
    };
    const auto normalize = [&](runtime::CommandBuffer& commands, const Layers::Norm& norm,
                               const TensorView& x, const TensorView* residual,
                               const TensorView& out) {
        norms_->encode(commands, x, config_.groups, runtime::view(norm.gamma, DType::f32, {mid}),
                       runtime::view(norm.beta, DType::f32, {mid}), config_.eps, residual, true,
                       out, norm_scratch);
    };
    // A residual block over the stream in slot x: conv1 into slot a, its norm in place, conv2 into
    // slot b, then the stream = SiLU(norm(b) + stream).
    const auto block = [&](const Layers::Block& layers, int x, int a, int b,
                           const VolumeShape& shape, const std::string& label) {
        runtime::CommandBuffer commands = gpu_.begin("upscale: " + label);
        convolve(commands, *layers.conv1, slot(x, shape), shape, slot(a, shape));
        normalize(commands, layers.norm1, slot(a, shape), nullptr, slot(a, shape));
        convolve(commands, *layers.conv2, slot(a, shape), shape, slot(b, shape));
        const TensorView stream = slot(x, shape);
        normalize(commands, layers.norm2, slot(b, shape), &stream, stream);
        gpu_.commit(commands);
    };

    {
        runtime::CommandBuffer commands = gpu_.begin("upscale: initial");
        const TensorView input = runtime::view(denormalized, DType::f16, in.extents());
        encode_latent_in(*kernels_, commands, channels_first_view(latent, frames, height, width), 0,
                         statistics, input);
        convolve(commands, *layers_->initial, input, in, slot(0, low));
        normalize(commands, layers_->initial_norm, slot(0, low), nullptr, slot(0, low));
        gpu_.commit(commands);
    }
    for (std::size_t index = 0; index < layers_->before.size(); ++index) {
        block(layers_->before[index], 0, 1, 2, low, "block " + std::to_string(index));
    }
    {
        runtime::CommandBuffer commands = gpu_.begin("upscale: upsampler");
        convolve(commands, *layers_->upsampler, slot(0, low), low, slot(1, high));
        gpu_.commit(commands);
    }
    for (std::size_t index = 0; index < layers_->after.size(); ++index) {
        block(layers_->after[index], 1, 2, 0, high,
              "block " + std::to_string(index) + " after the upsampler");
    }
    {
        runtime::CommandBuffer commands = gpu_.begin("upscale: final");
        const TensorView out =
            TensorView::dense(DType::f16, result.extents(), output.address, output.host);
        convolve(commands, *layers_->final, slot(1, high), high, out);
        encode_latent_out(*kernels_, commands, out, statistics, out);
        finite_->encode(commands, out);
        gpu_.wait(gpu_.commit(commands));
    }
    if (const std::optional<std::int64_t> index = finite_->first()) {
        require(false, "the upscaled latent is not finite at token " + std::to_string(*index / c) +
                           ", channel " + std::to_string(*index % c));
    }
}

}  // namespace kinomtl::ltx2
