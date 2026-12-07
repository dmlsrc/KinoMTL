// LTX's conv video encoder on one image, a small configuration of LTX's block order and multipliers
// with synthetic BF16 weights, against the encoder written out in double on the CPU in 3-D: every
// convolution causal over the frames, two copies of the first frame before them; a downsampling
// that halves time first padding the frame to two, its residual the mean of each group of its
// input's space-to-depth channels, then its convolution's output rearranged space to depth; the
// residual blocks with PixelNorm and SiLU; conv_out's means only, normalized by the per-channel
// statistics. So the GPU's one-frame form, each convolution a 3x3 one over summed taps and each
// time-halving store doubled, is checked against the full one. The encoder binds LTX-2.5's conv VAE
// keys and LTX-2.3's "vae." ones beside a decoder's, to the same bits, as it gives at one tile row
// per band and four channels per filter slab; it refuses a missing, misshapen or unexpected tensor,
// pixels whose sides the space scale does not divide, and a latent that is not finite. A residual
// stream driven past FP16's range after the last downsampling, as LTX's is on a photo, encodes as
// the CPU's through the FP32 tail, and overflows without it. Nine frames encode as the CPU encodes
// them, two latent frames, through the convolutions causal in time.
#include "engine/models/ltx2/conv_video_encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/kernels/winograd_reference.hpp"
#include "tests/engine/models/ltx2/vae_fixture.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using kernels::VolumeShape;
using ltx2::ConvEncoderBlock;
using ltx2::ConvEncoderConfig;
using ltx2::ConvVideoEncoder;
using runtime::DType;
using test::Stored;

ConvEncoderConfig small_config() {
    using Kind = ConvEncoderBlock::Kind;
    ConvEncoderConfig config;
    config.latent_channels = 8;
    config.base_channels = 16;
    // LTX's order and multipliers, one residual block per group: 16, 32, 64, 128, 128 channels.
    config.blocks = {
        {Kind::res, 1}, {Kind::compress_space, 2}, {Kind::res, 1}, {Kind::compress_time, 2},
        {Kind::res, 1}, {Kind::compress_all, 2},   {Kind::res, 1}, {Kind::compress_all, 1},
        {Kind::res, 1}};
    return config;
}

struct Conv {
    std::string key;
    int in;
    int out;
    bool normalize;
    Stored weight;
    Stored bias;
};

struct Model {
    struct Step {
        enum class Kind { conv, res_block, downsample };
        Kind kind;
        std::size_t conv;
        int t = 1;  // a downsampling's strides and output channels
        int s = 1;
        int out = 0;
    };
    ConvEncoderConfig config;
    std::vector<Conv> convs;
    std::vector<Step> steps;
    Stored std_of_means;
    Stored mean_of_means;
};

Model make_model(const ConvEncoderConfig& config, std::uint64_t seed) {
    Model model;
    model.config = config;
    const auto add = [&](const std::string& key, int in, int out, bool normalize) {
        test::ConvWeights w = test::conv_weights(in, out, 27, seed);
        model.convs.push_back({key, in, out, normalize, std::move(w.weight), std::move(w.bias)});
        return model.convs.size() - 1;
    };
    using Step = Model::Step;
    int channels = config.base_channels;
    model.steps.push_back({Step::Kind::conv, add("conv_in.conv", 48, channels, false)});
    for (std::size_t index = 0; index < config.blocks.size(); ++index) {
        const ConvEncoderBlock& block = config.blocks[index];
        const std::string prefix = "down_blocks." + std::to_string(index);
        if (block.kind == ConvEncoderBlock::Kind::res) {
            for (int r = 0; r < block.count; ++r) {
                const std::string res = prefix + ".res_blocks." + std::to_string(r);
                const std::size_t first = add(res + ".conv1.conv", channels, channels, true);
                add(res + ".conv2.conv", channels, channels, true);
                model.steps.push_back({Step::Kind::res_block, first});
            }
            continue;
        }
        const int t = block.kind == ConvEncoderBlock::Kind::compress_space ? 1 : 2;
        const int s = block.kind == ConvEncoderBlock::Kind::compress_time ? 1 : 2;
        const int out = channels * block.count;
        model.steps.push_back({Step::Kind::downsample,
                               add(prefix + ".conv.conv", channels, out / (t * s * s), false), t, s,
                               out});
        channels = out;
    }
    model.steps.push_back(
        {Step::Kind::conv, add("conv_out.conv", channels, config.latent_channels + 1, true)});
    auto [means, spreads] =
        test::latent_statistics(static_cast<std::size_t>(config.latent_channels), seed);
    model.mean_of_means = std::move(means);
    model.std_of_means = std::move(spreads);
    return model;
}

// The model's tensors under `prefix`, with the statistics; `skip` leaves one out, `extra` adds
// one the encoder does not know, and a decoder tensor sorts among them, as in an LTX checkpoint.
void write_model(const std::filesystem::path& path, const Model& model, const std::string& prefix,
                 const std::string& statistics_prefix, const std::string& skip = "",
                 bool extra = false) {
    std::vector<runtime::TensorData> tensors;
    for (const Conv& conv : model.convs) {
        if (prefix + conv.key + ".weight" != skip) {
            tensors.push_back({prefix + conv.key + ".weight",
                               DType::bf16,
                               {conv.out, conv.in, 3, 3, 3},
                               test::as_bytes(conv.weight.bits)});
        }
        tensors.push_back(
            {prefix + conv.key + ".bias", DType::bf16, {conv.out}, test::as_bytes(conv.bias.bits)});
    }
    static const std::vector<std::uint16_t> other(64, 0x3F80);
    tensors.push_back({"decoder.conv_in.conv.weight", DType::bf16, {64}, test::as_bytes(other)});
    if (extra) {
        tensors.push_back(
            {prefix + "down_blocks.9.conv.conv.weight", DType::bf16, {64}, test::as_bytes(other)});
    }
    test::add_statistics(tensors, statistics_prefix, model.config.latent_channels,
                         model.mean_of_means, model.std_of_means);
    runtime::write_safetensors(path, nullptr, tensors);
}

// --- the encoder in double ---

// A causal 3x3x3 convolution, FHWC: frames before the first are copies of it (two of them),
// spatial padding zeros.
std::vector<double> conv_causal(const std::vector<double>& x, const VolumeShape& shape,
                                const Conv& conv) {
    return test::conv_exact(x, shape, conv.weight.values, conv.bias.values, conv.out,
                            test::TimeEdges::causal);
}

// [F, H, W, C] to [F / t, H / s, W / s, C t s s], channel c t s s + dt s s + dy s + dx.
std::vector<double> space_to_depth(const std::vector<double>& x, const VolumeShape& shape, int t,
                                   int s, VolumeShape& out) {
    out = {shape.frames / t, shape.height / s, shape.width / s, shape.channels * t * s * s};
    std::vector<double> y(static_cast<std::size_t>(out.elements()));
    for (std::int64_t f = 0; f < shape.frames; ++f) {
        for (std::int64_t r = 0; r < shape.height; ++r) {
            for (std::int64_t c = 0; c < shape.width; ++c) {
                for (std::int64_t k = 0; k < shape.channels; ++k) {
                    const std::int64_t channel = ((k * t + f % t) * s + r % s) * s + c % s;
                    y[static_cast<std::size_t>(
                        (((f / t) * out.height + r / s) * out.width + c / s) * out.channels +
                        channel)] =
                        x[static_cast<std::size_t>(
                            ((f * shape.height + r) * shape.width + c) * shape.channels + k)];
                }
            }
        }
    }
    return y;
}

std::vector<double> encode_exact(const Model& model, const std::vector<double>& pixels,
                                 std::int64_t frames, std::int64_t height, std::int64_t width) {
    using Step = Model::Step;
    VolumeShape shape{frames, height, width, 48};
    std::vector<double> x = pixels;
    for (std::size_t index = 0; index < model.steps.size(); ++index) {
        const Step& step = model.steps[index];
        const Conv& conv = model.convs[step.conv];
        if (step.kind == Step::Kind::res_block) {
            const Conv& second = model.convs[step.conv + 1];
            const std::vector<double> h =
                conv_causal(test::conv_input(x, shape, true), shape, conv);
            const std::vector<double> delta =
                conv_causal(test::conv_input(h, shape, true), shape, second);
            for (std::size_t i = 0; i < x.size(); ++i) {
                x[i] += delta[i];
            }
        } else if (step.kind == Step::Kind::downsample) {
            // The first frame repeated before a time-halving downsampling.
            VolumeShape padded = shape;
            std::vector<double> input = x;
            if (step.t == 2) {
                input.insert(input.begin(), x.begin(),
                             x.begin() + static_cast<std::ptrdiff_t>(shape.height * shape.width *
                                                                     shape.channels));
                padded.frames += 1;
            }
            VolumeShape packed_shape;
            const std::vector<double> packed =
                space_to_depth(input, padded, step.t, step.s, packed_shape);
            const std::int64_t group = packed_shape.channels / step.out;
            const VolumeShape conv_shape{padded.frames, padded.height, padded.width, conv.out};
            VolumeShape out_shape;
            std::vector<double> y = space_to_depth(conv_causal(input, padded, conv), conv_shape,
                                                   step.t, step.s, out_shape);
            for (std::int64_t p = 0; p < out_shape.pixels(); ++p) {
                for (std::int64_t d = 0; d < step.out; ++d) {
                    double mean = 0.0;
                    for (std::int64_t j = 0; j < group; ++j) {
                        mean += packed[static_cast<std::size_t>(p * packed_shape.channels +
                                                                d * group + j)];
                    }
                    y[static_cast<std::size_t>(p * step.out + d)] +=
                        mean / static_cast<double>(group);
                }
            }
            x = std::move(y);
            shape = out_shape;
        } else {
            x = conv_causal(test::conv_input(x, shape, conv.normalize), shape, conv);
            shape.channels = conv.out;
        }
    }
    // The means, normalized: channels [0, latent) of conv_out's 1 + latent.
    const std::int64_t latent = model.config.latent_channels;
    std::vector<double> means;
    for (std::int64_t p = 0; p < shape.pixels(); ++p) {
        for (std::int64_t c = 0; c < latent; ++c) {
            means.push_back((x[static_cast<std::size_t>(p * shape.channels + c)] -
                             model.mean_of_means.values[static_cast<std::size_t>(c)]) /
                            model.std_of_means.values[static_cast<std::size_t>(c)]);
        }
    }
    return means;
}

// --- checks ---

// The encoder's FP16 Winograd rounding over its 23 convolutions measures 0.96% of the latent's RMS
// and 0.98% of its largest value here; a misrouted block, residual or channel is wrong by the
// latent's full size.
constexpr double kRmsRelative = 1.0 / 32;
constexpr double kMaxRelative = 1.0 / 32;

struct Encoded {
    std::vector<std::uint16_t> bits;
    std::string refusal;
};

// Encodes `frames` frames of `height` x `width` patchified pixels, one image as rank 3.
Encoded run_encode(runtime::Gpu& gpu, const std::filesystem::path& path,
                   const ConvEncoderConfig& config, const Stored& pixels, std::int64_t frames,
                   std::int64_t height, std::int64_t width,
                   ConvVideoEncoder::Options options = {}) {
    Encoded result;
    try {
        const runtime::SafetensorsFile file(path);
        ConvVideoEncoder encoder(gpu, file, config, options);
        runtime::Buffer input = gpu.new_buffer(pixels.bits.size() * 2, runtime::Storage::shared,
                                               runtime::Residency::activations, "pixels");
        input.bytes().copy_from(
            std::as_bytes(std::span(pixels.bits)).first(pixels.bits.size() * 2));
        const std::int64_t lh = height * config.patch_size / config.space_scale();
        const std::int64_t lw = width * config.patch_size / config.space_scale();
        const std::int64_t lf = 1 + (frames - 1) / config.time_scale();
        const std::int64_t count = lf * lh * lw * config.latent_channels;
        runtime::Buffer latent =
            gpu.new_buffer(static_cast<std::size_t>(count) * 2, runtime::Storage::shared,
                           runtime::Residency::activations, "latent");
        if (frames == 1) {
            encoder.encode(runtime::view(input, DType::f16, {height, width, 48}),
                           runtime::view(latent, DType::f16, {lh, lw, config.latent_channels}));
        } else {
            encoder.encode(runtime::view(input, DType::f16, {frames, height, width, 48}),
                           runtime::view(latent, DType::f16, {lf, lh, lw, config.latent_channels}));
        }
        const auto bits = latent.bytes().values<std::uint16_t>();
        result.bits.assign(bits.begin(), bits.begin() + count);
    } catch (const Error& error) {
        result.refusal = error.what();
    }
    return result;
}

// A 64x96 image, patchified: 16 x 24 pixels of 48 channels.
constexpr std::int64_t kHeight = 16, kWidth = 24;

Stored test_pixels() {
    return test::normal_values(static_cast<std::size_t>(kHeight * kWidth * 48), 0.5f, DType::f16,
                               7);
}

// Encodes, checks the latent against `exact`, the CPU's, and returns its bits.
std::vector<std::uint16_t> check_encode(runtime::Gpu& gpu, const std::filesystem::path& path,
                                        const Model& model, const std::vector<double>& exact,
                                        const std::string& name,
                                        ConvVideoEncoder::Options options = {}) {
    const Encoded encoded =
        run_encode(gpu, path, model.config, test_pixels(), 1, kHeight, kWidth, options);
    KINOMTL_EXPECT(
        encoded.refusal.empty() && encoded.bits.size() == exact.size(),
        name + ": encodes " + std::to_string(exact.size()) + " values: " + encoded.refusal);
    if (encoded.bits.size() != exact.size()) {
        return encoded.bits;
    }
    const test::Deviation error =
        test::measure(runtime::HostBytes(std::as_bytes(std::span(encoded.bits))), exact);
    std::print(
        "{}: max |error| {:.3g} of max {:.3g} ({:.3g}), rms error {:.3g} of rms {:.3g} ({:.3g})\n",
        name.c_str(), error.max_abs, error.max_ref, error.max_abs / error.max_ref, error.rms,
        error.ref_rms, error.rms / error.ref_rms);
    KINOMTL_EXPECT(error.finite, name + ": the latent is not finite");
    KINOMTL_EXPECT(error.rms <= kRmsRelative * error.ref_rms,
                   name + ": the RMS error is too large");
    KINOMTL_EXPECT(error.max_abs <= kMaxRelative * error.max_ref,
                   name + ": the largest error is too large");
    return encoded.bits;
}

// The last downsampling's weights scaled by 2^16, so the residual stream after it passes FP16's
// range as LTX's does on a photo (2.1e5): encoded as the CPU encodes it with its FP32 tail, and
// not finite without it.
void check_loud_tail(runtime::Gpu& gpu, const std::filesystem::path& dir, const Model& model) {
    Model loud = model;
    std::size_t last = 0;
    for (const Model::Step& step : loud.steps) {
        if (step.kind == Model::Step::Kind::downsample) {
            last = step.conv;
        }
    }
    for (Stored* stored : {&loud.convs[last].weight, &loud.convs[last].bias}) {
        for (std::size_t i = 0; i < stored->bits.size(); ++i) {
            stored->bits[i] = test::to_bf16(static_cast<float>(stored->values[i] * 65536.0));
            stored->values[i] = test::from_bf16(stored->bits[i]);
        }
    }
    const std::filesystem::path path = dir / "loud.safetensors";
    write_model(path, loud, "encoder.", "");
    const std::vector<double> exact = encode_exact(loud, test_pixels().values, 1, kHeight, kWidth);
    check_encode(gpu, path, loud, exact, "a tail past FP16's range");
    ConvVideoEncoder::Options fp16;
    fp16.fp32_tail = false;
    const Encoded encoded =
        run_encode(gpu, path, loud.config, test_pixels(), 1, kHeight, kWidth, fp16);
    KINOMTL_EXPECT(encoded.refusal.find("not finite") != std::string::npos,
                   "the same tail in FP16 overflows: " + encoded.refusal);
}

// Nine frames, 1 + 8 of them, of 32x64 pixels: two latent frames, against the CPU's 3-D encoder,
// every convolution causal and the first frame taken once more before each halving of time; the
// same bits at one tile row per band and four channels per filter slab. Eight frames are refused.
void check_frames(runtime::Gpu& gpu, const std::filesystem::path& path, const Model& model) {
    constexpr std::int64_t frames = 9, height = 8, width = 16;
    const Stored pixels = test::normal_values(
        static_cast<std::size_t>(frames * height * width * 48), 0.5f, DType::f16, 11);
    const std::vector<double> exact = encode_exact(model, pixels.values, frames, height, width);
    const Encoded encoded = run_encode(gpu, path, model.config, pixels, frames, height, width);
    KINOMTL_EXPECT(
        encoded.refusal.empty() && encoded.bits.size() == exact.size(),
        "frames: encode " + std::to_string(exact.size()) + " values: " + encoded.refusal);
    if (encoded.bits.size() != exact.size()) {
        return;
    }
    const test::Deviation error =
        test::measure(runtime::HostBytes(std::as_bytes(std::span(encoded.bits))), exact);
    std::print(
        "nine frames: max |error| {:.3g} of max {:.3g} ({:.3g}), rms error {:.3g} of rms {:.3g} "
        "({:.3g})\n",
        error.max_abs, error.max_ref, error.max_abs / error.max_ref, error.rms, error.ref_rms,
        error.rms / error.ref_rms);
    KINOMTL_EXPECT(error.finite, "frames: the latent is not finite");
    KINOMTL_EXPECT(error.rms <= kRmsRelative * error.ref_rms, "frames: the RMS error is too large");
    KINOMTL_EXPECT(error.max_abs <= kMaxRelative * error.max_ref,
                   "frames: the largest error is too large");
    ConvVideoEncoder::Options narrow;
    narrow.band_budget = 1;
    narrow.filter_slab = 4;
    KINOMTL_EXPECT(
        run_encode(gpu, path, model.config, pixels, frames, height, width, narrow).bits ==
            encoded.bits,
        "frames: one tile row per band and four channels per filter slab give the same bits");
    const std::string refusal =
        run_encode(gpu, path, model.config, pixels, 8, height, width).refusal;
    KINOMTL_EXPECT(refusal.find("F = 1 + 8 k") != std::string::npos,
                   "eight frames are refused: " + refusal);
}

void check_refusals(runtime::Gpu& gpu, const std::filesystem::path& dir, const Model& model) {
    const Stored pixels = test::normal_values(16 * 24 * 48, 0.5f, DType::f16, 7);
    const auto refused = [&](const std::filesystem::path& path, const ConvEncoderConfig& config,
                             std::int64_t height, std::int64_t width) {
        return run_encode(gpu, path, config, pixels, 1, height, width).refusal;
    };
    const std::filesystem::path missing = dir / "missing.safetensors";
    write_model(missing, model, "encoder.", "",
                "encoder.down_blocks.2.res_blocks.0.conv1.conv.weight");
    KINOMTL_EXPECT(
        refused(missing, model.config, 16, 24).find("conv1.conv.weight") != std::string::npos,
        "a missing tensor is named: " + refused(missing, model.config, 16, 24));
    const std::filesystem::path extra = dir / "extra.safetensors";
    write_model(extra, model, "encoder.", "", "", true);
    KINOMTL_EXPECT(refused(extra, model.config, 16, 24).find("does not use") != std::string::npos,
                   "an unexpected encoder tensor is refused");
    ConvEncoderConfig wider = model.config;
    wider.base_channels = 20;
    const std::filesystem::path good = dir / "ltx25.safetensors";
    KINOMTL_EXPECT(refused(good, wider, 16, 24).find("conv_in.conv") != std::string::npos,
                   "a tensor of another shape is refused");
    KINOMTL_EXPECT(refused(good, model.config, 12, 24).find("divisible") != std::string::npos,
                   "sides that do not divide by the space scale are refused");
    // An overflowing latent: conv_out's biases far past FP16's range.
    Model loud = model;
    test::fill_bf16(loud.convs.back().bias, 1.0e6f);
    const std::filesystem::path overflow = dir / "overflow.safetensors";
    write_model(overflow, loud, "encoder.", "");
    KINOMTL_EXPECT(refused(overflow, model.config, 16, 24).find("not finite") != std::string::npos,
                   "a latent that is not finite is refused");
}

}  // namespace

int main() {
    return test::run("conv_video_encoder", [] {
        test::TemporaryDirectory dir;
        const Model model = make_model(small_config(), 1);
        const std::vector<double> exact =
            encode_exact(model, test_pixels().values, 1, kHeight, kWidth);
        // LTX-2.5's conv VAE file keys its tensors without a prefix; LTX-2.3's checkpoint under
        // "vae.", beside the decoder's.
        const std::filesystem::path ltx25 = dir.path / "ltx25.safetensors";
        const std::filesystem::path ltx23 = dir.path / "ltx23.safetensors";
        write_model(ltx25, model, "encoder.", "");
        write_model(ltx23, model, "vae.encoder.", "vae.");
        runtime::Gpu gpu;
        const std::vector<std::uint16_t> bits =
            check_encode(gpu, ltx25, model, exact, "LTX-2.5 keys");
        KINOMTL_EXPECT(check_encode(gpu, ltx23, model, exact, "LTX-2.3 keys") == bits,
                       "LTX-2.3's keys encode to the same bits");
        ConvVideoEncoder::Options narrow;
        narrow.band_budget = 1;  // one tile row per band
        narrow.filter_slab = 4;  // filters four output channels at a time
        KINOMTL_EXPECT(
            check_encode(gpu, ltx25, model, exact, "narrow bands and slabs", narrow) == bits,
            "one tile row per band and four channels per filter slab: the same bits");
        check_loud_tail(gpu, dir.path, model);
        check_frames(gpu, ltx25, model);
        check_refusals(gpu, dir.path, model);
    });
}
