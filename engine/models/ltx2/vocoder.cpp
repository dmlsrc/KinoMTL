#include "engine/models/ltx2/vocoder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <functional>
#include <set>
#include <span>
#include <string_view>
#include <tuple>

#include "engine/kernels/counts.hpp"
#include "engine/layers/conv1d.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::checked_product;
using kernels::checked_sum;
using kernels::i32;
using kernels::u32;
using layers::Conv1d;
using layers::ConvTranspose1d;
using layers::LayerOutput;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using runtime::TensorView;

constexpr Require require("LTX vocoder: ");

// The guard rows a conv1d input needs for the widest reach: the dilated convolutions' (k - 1) / 2
// times their dilation, the transposed convolutions' one, the outer convolutions' three.
constexpr int kInnerGuard = 25;
constexpr int kSumGuard = 1;
constexpr int kMelGuard = 3;
constexpr int kNoGuard = 0;

}  // namespace

int VocoderGeneratorConfig::upsampling() const {
    std::int64_t factor = 1;
    for (const int rate : upsample_rates) {
        require(rate > 0, "a generator's upsample rates must be positive");
        factor = checked_product({factor, rate}, "vocoder upsampling factor");
    }
    return i32(factor, "vocoder upsampling factor");
}

int VocoderGeneratorConfig::final_channels() const {
    require(initial_channels > 0, "a generator's initial channel count must be positive");
    int channels = initial_channels;
    for (std::size_t stage = 0; stage < upsample_rates.size(); ++stage) {
        require(channels % 2 == 0 && channels >= 2,
                "a generator's channels must halve at every stage");
        channels /= 2;
    }
    return channels;
}

VocoderConfig VocoderConfig::ltx() {
    VocoderConfig config;
    config.base.in_channels = 128;
    config.base.initial_channels = 1536;
    config.base.upsample_rates = {5, 2, 2, 2, 2, 2};
    config.base.upsample_kernels = {11, 4, 4, 4, 4, 4};
    config.base.clip_output = true;
    config.extension.in_channels = 128;
    config.extension.initial_channels = 512;
    config.extension.upsample_rates = {6, 5, 2, 2, 2};
    config.extension.upsample_kernels = {12, 11, 4, 4, 4};
    config.extension.clip_output = false;
    return config;
}

namespace {

// Which of a generator's convolutions have a bias; its upsamplers all do.
constexpr bool kPreBias = true, kBlockBias = true, kPostBias = false, kUpBias = true;

// Where a block's step d of `steps` adds its second convolution: x + conv2(...) into the block's
// state; the last dilation's into the blocks' sum, which the last of `blocks` divides by their
// count: the mean of the blocks.
LayerOutput block_output(std::size_t d, std::size_t steps, std::size_t block, std::size_t blocks,
                         const Signal& state, const Signal& y, const Signal& sum) {
    LayerOutput out;
    if (d + 1 < steps) {
        out.output = y;
        out.residual = &state;
    } else if (block == 0) {
        out.output = sum;
        out.residual = &state;
    } else {
        out.output = sum;
        out.residual = &sum;
        out.residual2 = &y;
        if (block + 1 == blocks) {
            out.scale = 1.0f / static_cast<float>(blocks);
        }
    }
    return out;
}

}  // namespace

// One generator's layers; activations are indices into the vocoder's packed parameters.
struct Vocoder::Generator {
    struct Step {
        std::size_t act1 = 0;
        std::unique_ptr<Conv1d> conv1;  // dilated
        std::size_t act2 = 0;
        std::unique_ptr<Conv1d> conv2;
    };
    VocoderGeneratorConfig config;
    std::unique_ptr<Conv1d> conv_pre;
    std::vector<std::unique_ptr<ConvTranspose1d>> ups;
    // [stage][block][dilation]: each stage's three AMP blocks.
    std::vector<std::vector<std::vector<Step>>> stages;
    std::size_t act_post = 0;
    std::unique_ptr<Conv1d> conv_post;
    std::vector<SnakeParameters> activations;
};

// The five signal buffers every stage of both generators reuses, each sized for its largest use.
struct Vocoder::Buffers {
    Buffer x;    // the stage's input (stream)
    Buffer y;    // a block's running state (stream)
    Buffer sum;  // the blocks' sum, then the next stage's transposed convolution's input (stream)
    Buffer t;    // an activation's output, a convolution's input (inner)
    Buffer t2;   // a dilated convolution's output (inner)
};

Vocoder::Vocoder(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                 const VocoderConfig& config, const Options& options)
    : gpu_(gpu), config_(config), options_(options) {
    const Precision& p = options.precision;
    for (const DType dtype : {p.stream, p.inner, p.weights}) {
        require(dtype == DType::f32 || dtype == DType::f16,
                "signals and weights are kept in F32 or F16");
    }
    require(config.mel_bins > 0 && config.input_rate > 0 && config.output_rate > 0 &&
                config.hop > 0 && config.n_fft >= config.hop,
            "mel bins, sample rates and the hop must be positive, with n_fft at least the hop");
    const auto mel_channels = checked_product({config.mel_bins, 2}, "vocoder mel channels");
    require(config.channels == 2 && config.base.in_channels == mel_channels &&
                config.extension.in_channels == mel_channels,
            "only stereo vocoders whose generators read both channels' mel bins are supported");
    require(
        config.output_rate % config.input_rate == 0 && config.output_rate / config.input_rate == 3,
        "the bandwidth extension's skip resampler is 3x");
    require(config.extension.upsampling() ==
                checked_product({config.hop, config.output_rate / config.input_rate},
                                "vocoder extension upsampling"),
            "the bandwidth extension's upsampling does not match its hop");
    for (const VocoderGeneratorConfig* generator : {&config.base, &config.extension}) {
        require(!generator->upsample_rates.empty() &&
                    generator->upsample_rates.size() == generator->upsample_kernels.size() &&
                    generator->block_kernels.size() == 3 && generator->dilations.size() == 3,
                "a generator needs matching upsample rates and kernels and three blocks of "
                "three dilations");
        (void)generator->upsampling();
        (void)generator->final_channels();
        for (std::size_t stage = 0; stage < generator->upsample_rates.size(); ++stage) {
            require(generator->upsample_kernels[stage] >= generator->upsample_rates[stage],
                    "an upsampling kernel must be at least its rate");
        }
    }

    const std::string prefix = "vocoder.";
    require(file.find(prefix + "vocoder.conv_pre.weight") != nullptr,
            file.path().string() + " has no LTX vocoder (no vocoder.vocoder.conv_pre.weight)");
    windows_ = std::make_unique<runtime::FileWindows>(
        gpu, file, Residency::weights,
        [&](const runtime::TensorInfo& tensor) { return tensor.name.starts_with(prefix); });
    memory_.mapped += windows_->mapped_bytes();
    products_ = std::make_unique<kernels::ProductKernels>(gpu);
    kernels_ = std::make_unique<VocoderKernels>(gpu);
    values_ = std::make_unique<kernels::ValueKernels>(gpu);
    finite_ = std::make_unique<kernels::FiniteCheck>(gpu, *values_);

    // Every activation's parameters, packed in one F32 buffer that the GPU fills as the weights
    // are prepared: the 12 upsampler taps, the 12 low-pass taps, exp(alpha) and exp(beta) + 1e-9
    // per channel, in FP32.
    std::size_t packed = 0;  // floats
    struct Pending {
        Generator* generator;
        std::size_t activation;  // its index in the generator's activations
        std::size_t offset;      // its first float in the buffer
        std::int64_t channels;
        TensorView up, down, alpha, beta;  // as the file holds them
    };
    std::vector<Pending> pending;
    const auto tensor = [&](const std::string& key, std::initializer_list<std::int64_t> shape) {
        const TensorView view = windows_->view(key);
        bool ok = view.rank == static_cast<int>(shape.size());
        int axis = 0;
        for (const std::int64_t extent : shape) {
            ok = ok && view.dim(axis++) == extent;
        }
        std::string expected = "[";
        for (const std::int64_t extent : shape) {
            expected += (expected.size() > 1 ? ", " : "") + std::to_string(extent);
        }
        require(ok, key + " is " + view.describe() + ", not " + expected + "]");
        return view;
    };
    const auto add_activation = [&](Generator& generator, const std::string& key,
                                    std::int64_t channels) {
        const TensorView up = tensor(key + ".upsample.filter", {1, 1, 12});
        const TensorView down = tensor(key + ".downsample.lowpass.filter", {1, 1, 12});
        const TensorView alpha = tensor(key + ".act.alpha", {channels});
        const TensorView beta = tensor(key + ".act.beta", {channels});
        const std::size_t offset = packed;
        packed += 24 + 2 * static_cast<std::size_t>(channels);
        generator.activations.emplace_back();
        pending.push_back({&generator, generator.activations.size() - 1, offset, channels, up, down,
                           alpha, beta});
        return generator.activations.size() - 1;
    };
    const auto conv = [&](const std::string& key, std::int64_t out, std::int64_t in, int k,
                          int dilation, bool bias, std::vector<std::uint32_t> order = {}) {
        const TensorView weight = tensor(key + ".weight", {out, in, k});
        const TensorView bias_view = bias ? tensor(key + ".bias", {out}) : TensorView{};
        Conv1d::Options conv_options;
        conv_options.dilation = dilation;
        conv_options.weight_dtype = p.weights;
        conv_options.input_order = std::move(order);
        auto layer = std::make_unique<Conv1d>(gpu, *products_, weight, bias ? &bias_view : nullptr,
                                              conv_options, key);
        memory_.weights += layer->weight_bytes();
        return layer;
    };
    const auto build = [&](const VocoderGeneratorConfig& c, const std::string& key,
                           std::vector<std::uint32_t> input_order) {
        auto generator = std::make_unique<Generator>();
        generator->config = c;
        generator->conv_pre = conv(key + ".conv_pre", c.initial_channels, c.in_channels, 7, 1,
                                   kPreBias, std::move(input_order));
        std::int64_t channels = c.initial_channels;
        for (std::size_t stage = 0; stage < c.upsample_rates.size(); ++stage) {
            const int rate = c.upsample_rates[stage];
            const int kernel = c.upsample_kernels[stage];
            const std::string up_key = key + ".ups." + std::to_string(stage);
            const TensorView weight = tensor(up_key + ".weight", {channels, channels / 2, kernel});
            const TensorView bias = tensor(up_key + ".bias", {channels / 2});
            generator->ups.push_back(std::make_unique<ConvTranspose1d>(
                gpu, *products_, weight, &bias, rate, (kernel - rate) / 2, p.weights, up_key));
            memory_.weights += generator->ups.back()->weight_bytes();
            channels /= 2;
            std::vector<std::vector<Generator::Step>> blocks;
            for (std::size_t block = 0; block < c.block_kernels.size(); ++block) {
                const int k = c.block_kernels[block];
                const std::string block_key =
                    key + ".resblocks." + std::to_string(stage * c.block_kernels.size() + block);
                std::vector<Generator::Step> steps;
                for (std::size_t d = 0; d < c.dilations.size(); ++d) {
                    Generator::Step step;
                    const std::string index = "." + std::to_string(d);
                    step.act1 = add_activation(*generator, block_key + ".acts1" + index, channels);
                    step.conv1 = conv(block_key + ".convs1" + index, channels, channels, k,
                                      c.dilations[d], kBlockBias);
                    step.act2 = add_activation(*generator, block_key + ".acts2" + index, channels);
                    step.conv2 =
                        conv(block_key + ".convs2" + index, channels, channels, k, 1, kBlockBias);
                    steps.push_back(std::move(step));
                }
                blocks.push_back(std::move(steps));
            }
            generator->stages.push_back(std::move(blocks));
        }
        generator->act_post = add_activation(*generator, key + ".act_post", channels);
        generator->conv_post = conv(key + ".conv_post", config.channels, channels, 7, 1, kPostBias);
        return generator;
    };
    // The base generator reads the audio decoder's [T][mel bin][channel] mel: its column m * 2 + c
    // is the generator's input channel c * mel_bins + m.
    std::vector<std::uint32_t> mel_order;
    for (int column = 0; column < config.base.in_channels; ++column) {
        mel_order.push_back(
            static_cast<std::uint32_t>((column % 2) * config.mel_bins + column / 2));
    }
    base_ = build(config.base, prefix + "vocoder", std::move(mel_order));
    extension_ = build(config.extension, prefix + "bwe_generator", {});

    // The STFT's basis, [n_fft + 2][1][n_fft] (the real parts' rows, then the imaginary parts'),
    // and the mel basis, [mel_bins][n_fft / 2 + 1], read transposed as products' B.
    {
        const std::int64_t bins = config.n_fft / 2 + 1;
        const TensorView basis =
            tensor(prefix + "mel_stft.stft_fn.forward_basis", {2 * bins, 1, config.n_fft});
        kernels::WeightLayout layout;
        layout.depth = config.n_fft;
        layout.columns = 2 * bins;
        layout.stride_n = config.n_fft;
        layout.stride_k = 1;
        layout.slot_taps = {0};
        stft_basis_ = std::make_unique<kernels::ProductWeights>(gpu, *products_, basis, layout,
                                                                DType::f32, nullptr, "STFT basis");
        const TensorView mel = tensor(prefix + "mel_stft.mel_basis", {config.mel_bins, bins});
        kernels::WeightLayout mel_layout;
        mel_layout.depth = bins;
        mel_layout.columns = config.mel_bins;
        mel_layout.stride_n = bins;
        mel_layout.stride_k = 1;
        mel_layout.slot_taps = {0};
        mel_basis_ = std::make_unique<kernels::ProductWeights>(gpu, *products_, mel, mel_layout,
                                                               DType::f32, nullptr, "mel basis");
        memory_.weights += stft_basis_->bytes() + mel_basis_->bytes();
    }

    snake_parameters_ = gpu.new_buffer(packed * sizeof(float), Storage::shared, Residency::weights,
                                       "SnakeBeta parameters");
    for (const Pending& entry : pending) {
        const std::uint64_t base = snake_parameters_.gpu_address() + entry.offset * sizeof(float);
        entry.generator->activations[entry.activation] = {
            base, base + 12 * sizeof(float), base + 24 * sizeof(float),
            base + (24 + static_cast<std::uint64_t>(entry.channels)) * sizeof(float)};
    }
    const std::array<float, 43> taps = skip_resampler_taps();
    skip_taps_ =
        gpu.new_buffer(sizeof(taps), Storage::shared, Residency::weights, "skip resampler taps");
    skip_taps_.bytes().copy_from(std::as_bytes(std::span(taps)).first(sizeof(taps)));
    memory_.weights += snake_parameters_.size() + skip_taps_.size();

    runtime::CommandBuffer commands = gpu.begin("prepare vocoder weights");
    for (const Pending& entry : pending) {
        const auto part = [&](std::size_t first, std::initializer_list<std::int64_t> shape) {
            return runtime::view(snake_parameters_, DType::f32, shape,
                                 (entry.offset + first) * sizeof(float));
        };
        const auto channels = static_cast<std::size_t>(entry.channels);
        kernels::encode_map(*values_, commands, entry.up, part(0, {1, 1, 12}));
        kernels::encode_map(*values_, commands, entry.down, part(12, {1, 1, 12}));
        kernels::encode_map(*values_, commands, entry.alpha, part(24, {entry.channels}),
                            {kernels::ValueMap::Operation::exp_add, 0.0f});
        kernels::encode_map(*values_, commands, entry.beta, part(24 + channels, {entry.channels}),
                            {kernels::ValueMap::Operation::exp_add, 1e-9f});
    }
    for (const Generator* generator : {base_.get(), extension_.get()}) {
        generator->conv_pre->prepare(commands);
        for (const auto& up : generator->ups) {
            up->prepare(commands);
        }
        for (const auto& blocks : generator->stages) {
            for (const auto& steps : blocks) {
                for (const auto& step : steps) {
                    step.conv1->prepare(commands);
                    step.conv2->prepare(commands);
                }
            }
        }
        generator->conv_post->prepare(commands);
    }
    stft_basis_->prepare(commands);
    mel_basis_->prepare(commands);
    gpu.wait(gpu.commit(commands));
    build_pipelines();
}

void Vocoder::build_pipelines() const {
    runtime::run_concurrently(pipeline_builds(*products_, config_, options_.precision));
}

std::vector<std::function<void()>> Vocoder::pipeline_builds(const kernels::ProductKernels& kernels,
                                                            const VocoderConfig& config,
                                                            const Precision& p) {
    // Each kind of product synthesize() and vocode() run: the convolutions read their widths at
    // run time, so their weights' type, bias and epilogue alone choose a pipeline, and each kind
    // is built once.
    const auto rows = [](DType dtype) {
        Signal signal;
        signal.dtype = dtype;
        return signal;
    };
    const Signal stream = rows(p.stream), inner = rows(p.inner), audio = rows(DType::f32);
    std::vector<std::function<void()>> builds;
    std::set<std::tuple<bool, DType, DType, int, bool, bool>> kinds;
    const auto add = [&](bool bias, DType input, const LayerOutput& out) {
        const int residuals = out.residual2 != nullptr ? 2 : (out.residual != nullptr ? 1 : 0);
        if (kinds.emplace(bias, input, out.output.dtype, residuals, out.scale.has_value(), out.clip)
                .second) {
            // The job keeps its own stand-in residual signals.
            builds.emplace_back([&kernels, weights = p.weights, bias, input, out, residuals,
                                 stand_in = out.output] {
                LayerOutput call = out;
                call.residual = residuals >= 1 ? &stand_in : nullptr;
                call.residual2 = residuals >= 2 ? &stand_in : nullptr;
                (void)Conv1d::build_for(kernels, weights, bias, input, call);
            });
        }
    };
    for (const VocoderGeneratorConfig* g : {&config.base, &config.extension}) {
        // The base generator reads the decoder's FP16 mel, the extension its F32 one.
        add(kPreBias, g == &config.base ? DType::f16 : DType::f32, {.output = stream});
        const std::size_t blocks = g->block_kernels.size(), steps = g->dilations.size();
        for (std::size_t stage = 0; stage < g->upsample_rates.size(); ++stage) {
            add(kUpBias, p.stream, {.output = stream});
            for (std::size_t block = 0; block < blocks; ++block) {
                for (std::size_t d = 0; d < steps; ++d) {
                    add(kBlockBias, p.inner, {.output = inner});
                    add(kBlockBias, p.inner,
                        block_output(d, steps, block, blocks, stream, stream, stream));
                }
            }
        }
        add(kPostBias, p.inner, {.output = audio, .clip = g->clip_output});
    }
    // The STFT and the mel projection: F32 products of fixed bases, the second taking a log.
    for (const bool log : {false, true}) {
        builds.emplace_back([&kernels, log] {
            kernels::ProductCall call;
            call.epilogue.log = log;
            (void)kernels::product_pipeline(kernels, call);
        });
    }
    return builds;
}

Vocoder::~Vocoder() = default;

std::int64_t Vocoder::samples(std::int64_t mel_frames) const {
    return checked_product(
        {mel_frames, config_.base.upsampling(), config_.output_rate / config_.input_rate},
        "vocoder output samples");
}

int Vocoder::mel_guard() const { return kMelGuard; }

void Vocoder::synthesize(const Generator& generator, const Signal& input, const Signal& output,
                         Buffers& buffers, const std::string& label) {
    const VocoderGeneratorConfig& c = generator.config;
    const Precision& p = options_.precision;
    const auto& snake = generator.activations;
    std::int64_t rows = input.length;
    std::int64_t channels = c.initial_channels;
    std::uint64_t last = 0;
    {
        runtime::CommandBuffer commands = gpu_.begin(label + ": conv_pre");
        kernels::encode_clear_guards(*values_, commands, input);
        const Signal sum = Signal::in(buffers.sum, p.stream, rows, channels, kSumGuard);
        LayerOutput out;
        out.output = sum;
        generator.conv_pre->encode(*products_, commands, input, out);
        last = gpu_.commit(commands);
    }
    for (std::size_t stage = 0; stage < generator.stages.size(); ++stage) {
        runtime::CommandBuffer commands =
            gpu_.begin(label + ": stage " + std::to_string(stage + 1));
        const Signal previous = Signal::in(buffers.sum, p.stream, rows, channels, kSumGuard);
        kernels::encode_clear_guards(*values_, commands, previous);
        const ConvTranspose1d& up = *generator.ups[stage];
        rows = checked_product({rows, up.stride()}, "vocoder stage rows");
        channels /= 2;
        const Signal x = Signal::in(buffers.x, p.stream, rows, channels, kNoGuard);
        LayerOutput upsampled;
        upsampled.output = x;
        up.encode(*products_, commands, previous, upsampled);
        const Signal y = Signal::in(buffers.y, p.stream, rows, channels, kNoGuard);
        const Signal sum = Signal::in(buffers.sum, p.stream, rows, channels, kSumGuard);
        const Signal t = Signal::in(buffers.t, p.inner, rows, channels, kInnerGuard);
        const Signal t2 = Signal::in(buffers.t2, p.inner, rows, channels, kNoGuard);
        kernels::encode_clear_guards(*values_, commands, t);
        const auto& blocks = generator.stages[stage];
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            const auto& steps = blocks[block];
            for (std::size_t d = 0; d < steps.size(); ++d) {
                const Generator::Step& step = steps[d];
                const Signal& state = d == 0 ? x : y;
                encode_snake(*kernels_, commands, state, t, snake[step.act1]);
                LayerOutput inner;
                inner.output = t2;
                step.conv1->encode(*products_, commands, t, inner);
                encode_snake(*kernels_, commands, t2, t, snake[step.act2]);
                step.conv2->encode(
                    *products_, commands, t,
                    block_output(d, steps.size(), block, blocks.size(), state, y, sum));
            }
        }
        last = gpu_.commit(commands);
    }
    {
        runtime::CommandBuffer commands = gpu_.begin(label + ": conv_post");
        const Signal sum = Signal::in(buffers.sum, p.stream, rows, channels, kSumGuard);
        const Signal t = Signal::in(buffers.t, p.inner, rows, channels, kInnerGuard);
        kernels::encode_clear_guards(*values_, commands, t);
        encode_snake(*kernels_, commands, sum, t, snake[generator.act_post]);
        LayerOutput out;
        out.output = output;
        out.clip = c.clip_output;
        generator.conv_post->encode(*products_, commands, t, out);
        last = gpu_.commit(commands);
    }
    (void)last;
}

void Vocoder::vocode(const Signal& mel, const TensorView& pcm) {
    const VocoderConfig& c = config_;
    const auto mel_channels = checked_product({c.channels, c.mel_bins}, "vocoder mel channels");
    require(mel.dtype == DType::f16 && mel.channels == mel_channels && mel.length > 0 &&
                mel.guard >= kMelGuard && mel.address != 0,
            "the mel must be F16 [T, " + std::to_string(mel_channels) + "] with " +
                std::to_string(kMelGuard) + " guard rows, not " + mel.describe());
    const auto base_length =
        checked_product({mel.length, c.base.upsampling()}, "vocoder base samples");
    const std::int64_t samples = this->samples(mel.length);
    require(pcm.dtype == DType::f32 && pcm.rank == 2 && pcm.is_dense() && pcm.address != 0 &&
                pcm.dim(0) == samples && pcm.dim(1) == c.channels,
            "the waveform must be dense F32 [" + std::to_string(samples) + ", " +
                std::to_string(c.channels) + "], not " + pcm.describe());
    require(base_length % c.hop == 0, "the base audio's length is not a whole number of hops");
    const Precision& p = options_.precision;

    // Every stage's signal, both generators: the buffers' sizes.
    std::size_t stream_bytes = 0, sum_bytes = 0, inner_bytes = 0, t2_bytes = 0;
    const auto plan = [&](const VocoderGeneratorConfig& g, std::int64_t frames) {
        std::int64_t rows = frames, channels = g.initial_channels;
        sum_bytes = std::max(sum_bytes, Signal::bytes(p.stream, rows, channels, kSumGuard));
        for (const int rate : g.upsample_rates) {
            rows = checked_product({rows, rate}, "vocoder stage rows");
            channels /= 2;
            stream_bytes =
                std::max(stream_bytes, Signal::bytes(p.stream, rows, channels, kNoGuard));
            sum_bytes = std::max(sum_bytes, Signal::bytes(p.stream, rows, channels, kSumGuard));
            inner_bytes =
                std::max(inner_bytes, Signal::bytes(p.inner, rows, channels, kInnerGuard));
            t2_bytes = std::max(t2_bytes, Signal::bytes(p.inner, rows, channels, kNoGuard));
        }
    };
    const std::int64_t frames = base_length / c.hop;
    plan(c.base, mel.length);
    plan(c.extension, frames);

    // Form the complete allocation and offset plan before allocating any signal buffer. Each
    // channel's final STFT window ends at base_length + lead, inside its padded channel_stride.
    const std::int64_t lead = std::int64_t{c.n_fft} - c.hop;
    const auto channel_stride = checked_sum({lead, base_length, c.hop}, "vocoder channel stride");
    const auto bins = checked_sum({c.n_fft / 2, 1}, "vocoder spectrum bins");
    const auto spectrum_columns = checked_product({2, bins}, "vocoder spectrum columns");
    const auto spectrum_rows = checked_product({c.channels, frames}, "vocoder spectrum rows");
    const auto spectrum_elements =
        checked_product({spectrum_rows, spectrum_columns}, "vocoder spectrum elements");
    const auto magnitude_elements =
        checked_product({spectrum_rows, bins}, "vocoder magnitude elements");
    const auto base_row_elements =
        checked_product({c.channels, channel_stride}, "vocoder channel elements");
    const auto base_words = u32(base_row_elements, "vocoder clear words");
    (void)u32(spectrum_elements, "vocoder magnitude input elements");
    (void)u32(checked_product({samples, c.channels}, "vocoder residual elements"),
              "vocoder residual elements");
    const auto sample_offset = checked_product({lead, 4}, "vocoder first sample byte offset");
    const auto base_audio_bytes = Signal::bytes(DType::f32, base_length, c.channels, 0);
    const auto base_rows_bytes = checked_product({base_row_elements, 4}, "vocoder channel bytes");
    const auto spectrum_bytes = checked_product({spectrum_elements, 4}, "vocoder spectrum bytes");
    const auto magnitude_bytes =
        checked_product({magnitude_elements, 4}, "vocoder magnitude bytes");
    const auto mel_bytes = Signal::bytes(DType::f32, frames, mel_channels, kMelGuard);
    const auto residual_bytes = Signal::bytes(DType::f32, samples, c.channels, 0);

    std::vector<kernels::product::Group> stft_groups;
    std::vector<kernels::product::Tap> stft_taps;
    std::vector<kernels::product::Group> mel_groups;
    std::vector<kernels::product::Tap> mel_taps;
    for (int channel = 0; channel < c.channels; ++channel) {
        const auto tap = u32(channel, "vocoder channel tap");
        stft_groups.push_back(
            {tap, 1,
             u32(checked_product({channel, frames, spectrum_columns}, "vocoder STFT group offset"),
                 "vocoder STFT group offset"),
             0});
        stft_taps.push_back(
            {i32(checked_product({channel, channel_stride}, "vocoder STFT tap offset"),
                 "vocoder STFT tap offset"),
             0});
        mel_groups.push_back(
            {tap, 1,
             u32(checked_product({channel, c.mel_bins}, "vocoder mel group offset"),
                 "vocoder mel group offset"),
             0});
        mel_taps.push_back({i32(checked_product({channel, frames, bins}, "vocoder mel tap offset"),
                                "vocoder mel tap offset"),
                            0});
    }
    // Signal::bytes has already proved its size_t results fit signed 64 bits.
    const auto signal_bytes = checked_sum(
        {checked_product({2, static_cast<std::int64_t>(stream_bytes)}, "vocoder stream bytes"),
         static_cast<std::int64_t>(sum_bytes), static_cast<std::int64_t>(inner_bytes),
         static_cast<std::int64_t>(t2_bytes), static_cast<std::int64_t>(base_audio_bytes),
         base_rows_bytes, spectrum_bytes, magnitude_bytes, static_cast<std::int64_t>(mel_bytes),
         static_cast<std::int64_t>(residual_bytes)},
        "vocoder signal bytes");

    Buffers buffers;
    buffers.x = gpu_.new_buffer(stream_bytes, Storage::gpu_only, Residency::activations,
                                "vocoder stage input");
    buffers.y = gpu_.new_buffer(stream_bytes, Storage::gpu_only, Residency::activations,
                                "vocoder block state");
    buffers.sum =
        gpu_.new_buffer(sum_bytes, Storage::gpu_only, Residency::activations, "vocoder block sum");
    buffers.t = gpu_.new_buffer(inner_bytes, Storage::gpu_only, Residency::activations,
                                "vocoder activation");
    buffers.t2 = gpu_.new_buffer(t2_bytes, Storage::gpu_only, Residency::activations,
                                 "vocoder dilated convolution");

    // The base audio, interleaved, then each channel in a row of its own behind the STFT's causal
    // padding of n_fft - hop zeros, which the skip resampler reads by clamping.
    Buffer base_audio =
        gpu_.new_buffer(base_audio_bytes, Storage::gpu_only, Residency::activations, "base audio");
    Buffer base_rows = gpu_.new_buffer(static_cast<std::size_t>(base_rows_bytes), Storage::gpu_only,
                                       Residency::activations, "base audio by channel");
    Buffer spectrum = gpu_.new_buffer(static_cast<std::size_t>(spectrum_bytes), Storage::gpu_only,
                                      Residency::activations, "BWE spectrum");
    Buffer magnitude = gpu_.new_buffer(static_cast<std::size_t>(magnitude_bytes), Storage::gpu_only,
                                       Residency::activations, "BWE magnitude");
    Buffer bwe_mel =
        gpu_.new_buffer(mel_bytes, Storage::gpu_only, Residency::activations, "BWE mel");
    Buffer residual =
        gpu_.new_buffer(residual_bytes, Storage::gpu_only, Residency::activations, "BWE residual");
    memory_.signals = static_cast<std::size_t>(signal_bytes);
    const std::uint64_t first_sample =
        base_rows.gpu_address() + static_cast<std::uint64_t>(sample_offset);

    const Signal base_signal = Signal::in(base_audio, DType::f32, base_length, c.channels, 0);
    synthesize(*base_, mel, base_signal, buffers, "vocoder base");
    const Signal mel_signal = Signal::in(bwe_mel, DType::f32, frames, mel_channels, kMelGuard);
    {
        runtime::CommandBuffer commands = gpu_.begin("vocoder: BWE mel");
        // Zeros behind and after each channel's samples, then the samples.
        kernels::encode_fill_zero(*values_, commands, base_rows.gpu_address(), base_words);
        encode_deinterleave(*kernels_, commands, base_signal, first_sample, channel_stride);
        // The causal STFT: frame f of channel c is samples [f hop - lead, f hop - lead + n_fft).
        kernels::ProductCall stft;
        stft.a = base_rows.gpu_address();
        stft.b = stft_basis_->address();
        stft.c = spectrum.gpu_address();
        stft.rows = frames;
        stft.columns = spectrum_columns;
        stft.depth = c.n_fft;
        stft.a_row_stride = c.hop;
        stft.c_row_stride = spectrum_columns;
        stft.groups = stft_groups;
        stft.taps = stft_taps;
        kernels::encode_product(*products_, commands, stft);
        encode_magnitude(*kernels_, commands,
                         runtime::view(spectrum, DType::f32, {spectrum_rows, spectrum_columns}),
                         runtime::view(magnitude, DType::f32, {spectrum_rows, bins}));
        // log(max(mel, 1e-5)) of each channel into its block of mel_bins columns: the extension's
        // input channel c * mel_bins + m.
        kernels::encode_clear_guards(*values_, commands, mel_signal);
        kernels::ProductCall project;
        project.a = magnitude.gpu_address();
        project.b = mel_basis_->address();
        project.c = mel_signal.address;
        project.rows = frames;
        project.columns = c.mel_bins;
        project.depth = bins;
        project.a_row_stride = bins;
        project.c_row_stride = mel_channels;
        project.log_floor = 1e-5f;
        project.groups = mel_groups;
        project.taps = mel_taps;
        project.epilogue.log = true;
        kernels::encode_product(*products_, commands, project);
        gpu_.commit(commands);
    }
    const Signal residual_signal = Signal::in(residual, DType::f32, samples, c.channels, 0);
    synthesize(*extension_, mel_signal, residual_signal, buffers, "vocoder extension");
    {
        runtime::CommandBuffer commands = gpu_.begin("vocoder: mix");
        encode_finish(*kernels_, commands, first_sample, base_length, channel_stride,
                      skip_taps_.gpu_address(), residual_signal, pcm);
        finite_->encode(commands, pcm);
        gpu_.wait(gpu_.commit(commands));
    }
    if (const std::optional<std::int64_t> index = finite_->first()) {
        throw Error("LTX vocoder: the waveform is not finite at sample " +
                    std::to_string(*index / c.channels));
    }
}

}  // namespace kinomtl::ltx2
