// LTX's spatial upscaler on a small configuration of its structure (16 latent channels, 128 middle
// channels in GroupNorm's 32 groups, one residual block on each side of the upsampler), with
// synthetic BF16 weights in a file keyed as LTX's and the latent statistics in a VAE file of
// their own, against the same network in double on the CPU: denormalization, 3x3x3
// convolutions padded with zeros in time as well as space, GroupNorm with SiLU, the residual
// blocks, the upsampler's 3x3 convolution of each frame and 2x pixel shuffle, and normalization.
// Two runs give the same bits. The configuration comes from the tensors, and a file with a tensor
// the upscaler does not use is refused. A final convolution whose bias passes FP16's range, as an
// overflowing upscaler's would, is refused as a latent that is not finite, naming where.
#include "engine/models/ltx2/spatial_upscaler.hpp"

#include <cmath>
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
#include "tests/engine/models/ltx2/upscaler_checkpoint.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using kernels::ChannelPlacement;
using kernels::VolumeShape;
using runtime::DType;
using test::Stored;
using namespace test::upscaler;

// GroupNorm, an optional residual and SiLU in double, FHWC.
std::vector<double> norm_exact(const std::vector<double>& x, const VolumeShape& shape,
                               const Norm& norm, const std::vector<double>* residual) {
    const std::int64_t pixels = shape.frames * shape.height * shape.width;
    const std::int64_t group = shape.channels / kGroups;
    std::vector<double> y(x.size());
    for (std::int64_t g = 0; g < kGroups; ++g) {
        double sum = 0.0, squares = 0.0;
        for (std::int64_t p = 0; p < pixels; ++p) {
            for (std::int64_t k = 0; k < group; ++k) {
                sum += x[static_cast<std::size_t>(p * shape.channels + g * group + k)];
            }
        }
        const double n = static_cast<double>(pixels * group);
        const double mean = sum / n;
        for (std::int64_t p = 0; p < pixels; ++p) {
            for (std::int64_t k = 0; k < group; ++k) {
                const double d =
                    x[static_cast<std::size_t>(p * shape.channels + g * group + k)] - mean;
                squares += d * d;
            }
        }
        const double inverse = 1.0 / std::sqrt(squares / n + 1e-5);
        for (std::int64_t p = 0; p < pixels; ++p) {
            for (std::int64_t k = 0; k < group; ++k) {
                const auto c = static_cast<std::size_t>(g * group + k);
                const auto at = static_cast<std::size_t>(p * shape.channels) + c;
                double value =
                    (x[at] - mean) * inverse * norm.gamma.values[c] + norm.beta.values[c];
                if (residual != nullptr) {
                    value += (*residual)[at];
                }
                y[at] = value / (1.0 + std::exp(-value));
            }
        }
    }
    return y;
}

std::vector<double> conv3d(const Conv& conv, const std::vector<double>& x,
                           const VolumeShape& shape) {
    return test::conv_exact(x, shape, conv.weight.values, conv.bias.values, conv.out,
                            test::TimeEdges::zeros);
}

// The upscaler in double from the latent's FP16 values, token-major in and out.
std::vector<double> upscale_exact(const Model& model, const std::vector<double>& latent) {
    const VolumeShape in{kFrames, kHeight, kWidth, kLatent};
    std::vector<double> x(latent.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::size_t c = i % kLatent;
        // The denormalized latent is rounded to FP16, as the GPU stores it.
        x[i] = static_cast<double>(
            static_cast<_Float16>(latent[i] * model.deviation.values[c] + model.mean.values[c]));
    }
    const VolumeShape low{kFrames, kHeight, kWidth, kMid};
    const VolumeShape high{kFrames, 2 * kHeight, 2 * kWidth, kMid};
    std::vector<double> h = norm_exact(conv3d(model.convs[0], x, in), low, model.norms[0], nullptr);
    {
        const std::vector<double> a =
            norm_exact(conv3d(model.convs[1], h, low), low, model.norms[1], nullptr);
        h = norm_exact(conv3d(model.convs[2], a, low), low, model.norms[2], &h);
    }
    const Conv& up = model.convs[3];
    const VolumeShape up_shape{kFrames, kHeight, kWidth, 4 * kMid};
    h = test::place_exact(
        test::conv2d_exact(h, low, up.weight.values, up.bias.values, up.out, false), up_shape,
        ChannelPlacement::depth_to_space(1, 2, 2), high);
    {
        const std::vector<double> a =
            norm_exact(conv3d(model.convs[4], h, high), high, model.norms[3], nullptr);
        h = norm_exact(conv3d(model.convs[5], a, high), high, model.norms[4], &h);
    }
    std::vector<double> out = conv3d(model.convs[6], h, high);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::size_t c = i % kLatent;
        out[i] = (out[i] - model.mean.values[c]) / model.deviation.values[c];
    }
    return out;
}

// The final convolution's bias past FP16's range: the upscale refuses the latent, naming where.
void check_overflow(runtime::Gpu& gpu, const std::filesystem::path& directory, const Model& model) {
    Model loud = model;
    test::fill_bf16(loud.convs.back().bias, 1.0e6f);
    const std::filesystem::path upscaler_path = directory / "loud_upscaler.safetensors";
    const std::filesystem::path vae_path = directory / "loud_vae.safetensors";
    write_files(upscaler_path, vae_path, loud);
    const std::int64_t tokens = kFrames * kHeight * kWidth;
    const std::vector<_Float16> latent =
        test::normal_f16(static_cast<std::size_t>(tokens * kLatent), 0.0f, 1.0f, 77);
    runtime::Buffer latent_buffer = gpu.new_buffer(latent.size() * 2, runtime::Storage::shared,
                                                   runtime::Residency::activations, "latent");
    latent_buffer.bytes().copy_from(std::as_bytes(std::span(latent)).first(latent.size() * 2));
    runtime::Buffer out =
        gpu.new_buffer(static_cast<std::size_t>(4 * tokens * kLatent) * 2, runtime::Storage::shared,
                       runtime::Residency::activations, "upscaled");
    std::string refusal;
    try {
        const runtime::SafetensorsFile upscaler_file(upscaler_path);
        const runtime::SafetensorsFile vae_file(vae_path);
        ltx2::SpatialUpscaler upscaler(gpu, upscaler_file, vae_file);
        upscaler.upscale(runtime::view(latent_buffer, DType::f16, {tokens, kLatent}), kFrames,
                         kHeight, kWidth, runtime::view(out, DType::f16, {4 * tokens, kLatent}));
    } catch (const Error& error) {
        refusal = error.what();
    }
    KINOMTL_EXPECT(refusal.contains("the upscaled latent is not finite at token 0, channel 0"),
                   "a latent past FP16's range is refused: " + refusal);
}

}  // namespace

int main() {
    return test::run("spatial_upscaler", [] {
        runtime::Gpu gpu;
        const test::TemporaryDirectory directory;
        const Model model = make_model(41);
        const std::filesystem::path upscaler_path = directory.path / "upscaler.safetensors";
        const std::filesystem::path vae_path = directory.path / "vae.safetensors";
        write_files(upscaler_path, vae_path, model);
        const runtime::SafetensorsFile upscaler_file(upscaler_path);
        const runtime::SafetensorsFile vae_file(vae_path);

        const ltx2::SpatialUpscalerConfig config = ltx2::SpatialUpscalerConfig::of(upscaler_file);
        KINOMTL_EXPECT(config.latent_channels == kLatent && config.mid_channels == kMid &&
                           config.blocks_per_stage == 1,
                       "the configuration is 16 latent and 128 middle channels, one block a stage");
        ltx2::SpatialUpscaler upscaler(gpu, upscaler_file, vae_file);

        const std::int64_t tokens = kFrames * kHeight * kWidth;
        const std::vector<_Float16> latent =
            test::normal_f16(static_cast<std::size_t>(tokens * kLatent), 0.0f, 1.0f, 77);
        runtime::Buffer latent_buffer = gpu.new_buffer(latent.size() * 2, runtime::Storage::shared,
                                                       runtime::Residency::activations, "latent");
        latent_buffer.bytes().copy_from(std::as_bytes(std::span(latent)).first(latent.size() * 2));
        const std::int64_t out_tokens = 4 * tokens;
        std::vector<std::uint16_t> runs[2];
        for (std::vector<std::uint16_t>& bits : runs) {
            runtime::Buffer out = gpu.new_buffer(static_cast<std::size_t>(out_tokens * kLatent) * 2,
                                                 runtime::Storage::shared,
                                                 runtime::Residency::activations, "upscaled");
            upscaler.upscale(runtime::view(latent_buffer, DType::f16, {tokens, kLatent}), kFrames,
                             kHeight, kWidth,
                             runtime::view(out, DType::f16, {out_tokens, kLatent}));
            const auto data = out.bytes().values<std::uint16_t>();
            bits.assign(data.begin(), data.begin() + out_tokens * kLatent);
        }
        std::vector<double> values(latent.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<double>(latent[i]);
        }
        const std::vector<double> exact = upscale_exact(model, values);
        const test::Deviation error =
            test::measure(runtime::HostBytes(std::as_bytes(std::span(runs[0]))), exact);
        std::print(
            "spatial upscaler: [{:d}, {:d}, {:d}] -> [{:d}, {:d}, {:d}]: max |error| {:.3g} of max "
            "|exact| {:.3g} ({:.3g}), rms error {:.3g} of rms {:.3g} ({:.3g})\n",
            static_cast<long long>(kFrames), static_cast<long long>(kHeight),
            static_cast<long long>(kWidth), static_cast<long long>(kFrames),
            static_cast<long long>(2 * kHeight), static_cast<long long>(2 * kWidth), error.max_abs,
            error.max_ref, error.max_abs / error.max_ref, error.rms, error.ref_rms,
            error.rms / error.ref_rms);
        // FP16 Winograd rounding over seven convolutions; a wrong padding, norm, residual,
        // shuffle or statistic is wrong by the latent's size.
        KINOMTL_EXPECT(error.finite, "spatial upscaler: the latent is not finite");
        KINOMTL_EXPECT(error.rms <= error.ref_rms / 32,
                       "spatial upscaler: the RMS error is too large");
        KINOMTL_EXPECT(error.max_abs <= error.max_ref / 16,
                       "spatial upscaler: the largest error is too large");
        KINOMTL_EXPECT(runs[0] == runs[1], "spatial upscaler: two runs differ");

        // A tensor the upscaler would not use, such as a temporal upsampler's, is refused.
        const std::filesystem::path extra_path = directory.path / "extra.safetensors";
        write_files(extra_path, directory.path / "extra_vae.safetensors", model,
                    "temporal_upsampler.0.bias");
        bool refused = false;
        try {
            ltx2::SpatialUpscaler extra(gpu, runtime::SafetensorsFile(extra_path), vae_file);
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, "an upscaler file with a tensor it does not use is refused");
        check_overflow(gpu, directory.path, model);
    });
}
