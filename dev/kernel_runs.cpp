#include "dev/kernel_runs.hpp"

#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/rms_norm.hpp"
#include "engine/kernels/winograd.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kRmsNormWeighted = "rms_norm_weighted_fp32_opmath";
constexpr std::string_view kWinogradConv3d = "winograd_conv3d";
constexpr std::string_view kNames[] = {kRmsNormWeighted, kWinogradConv3d};

float read_scalar(const runtime::SafetensorsFile& file, std::string_view name) {
    const runtime::TensorInfo& tensor = file.tensor(name);
    if (tensor.dtype != runtime::DType::f32 || tensor.size != sizeof(float)) {
        throw Error(file.path().string() + ": " + std::string(name) +
                    " must be one F32 value, not a " +
                    std::string(runtime::dtype_name(tensor.dtype)) + " tensor of " +
                    std::to_string(tensor.size) + " bytes");
    }
    return runtime::HostBytes(file.bytes(tensor)).load<float>(0);
}

void run_rms_norm(const std::filesystem::path& input, const std::filesystem::path& output,
                  Leftovers* leftovers) {
    runtime::Gpu gpu;
    const runtime::SafetensorsFile file(input);
    const float eps = read_scalar(file, "eps");
    const float weight_offset = read_scalar(file, "weight_offset");
    const runtime::FileWindows windows(gpu, file, runtime::Residency::activations);
    // MLX writes headers without padding, so a tensor in its files may not be aligned to its
    // element size; such a tensor is copied instead of bound in place.
    std::vector<runtime::Buffer> copies;
    const auto gpu_view = [&](std::string_view name) {
        const runtime::TensorInfo& tensor = file.tensor(name);
        if (runtime::is_aligned(tensor)) {
            return windows.view(tensor);
        }
        copies.push_back(
            runtime::copy_to_buffer(gpu, file, tensor, runtime::Residency::activations));
        return runtime::view(copies.back(), tensor.dtype, tensor.shape);
    };
    const runtime::TensorView x = gpu_view("x");
    const runtime::TensorView weight = gpu_view("weight");
    if (weight.rank != 1 || weight.dim(0) < 1 || weight.dim(0) > std::numeric_limits<int>::max()) {
        throw Error(input.string() + ": weight must have one axis of 1 to " +
                    std::to_string(std::numeric_limits<int>::max()) + " elements, not " +
                    weight.describe());
    }
    const kernels::RmsNormWeighted norm(gpu, static_cast<int>(weight.dim(0)));

    runtime::Buffer out = gpu.new_buffer(x.nbytes(), runtime::Storage::shared,
                                         runtime::Residency::activations, "out");
    const std::vector<std::int64_t> shape(std::from_range, std::span(x.shape).first(x.rank));
    const runtime::TensorView y = runtime::view(out, runtime::DType::f16, shape);
    runtime::CommandBuffer commands =
        gpu.begin(std::string("kernel ") + std::string(kRmsNormWeighted));
    norm.encode(commands, x, weight, y, eps, weight_offset);
    gpu.wait(gpu.commit(commands));

    const runtime::TensorData result[] = {
        {"out", runtime::DType::f16, shape, out.bytes().read()},
    };
    runtime::write_safetensors(output, leftovers, result);
}

// The bound tensors of one kernel run's input file: in place, or copied when MLX's unpadded header
// leaves one misaligned.
class Inputs {
   public:
    Inputs(runtime::Gpu& gpu, const runtime::SafetensorsFile& file)
        : gpu_(gpu), file_(file), windows_(gpu, file, runtime::Residency::activations) {}

    runtime::TensorView view(std::string_view name) {
        const runtime::TensorInfo& tensor = file_.tensor(name);
        if (runtime::is_aligned(tensor)) {
            return windows_.view(tensor);
        }
        copies_.push_back(
            runtime::copy_to_buffer(gpu_, file_, tensor, runtime::Residency::activations));
        return runtime::view(copies_.back(), tensor.dtype, tensor.shape);
    }

   private:
    runtime::Gpu& gpu_;
    const runtime::SafetensorsFile& file_;
    runtime::FileWindows windows_;
    std::vector<runtime::Buffer> copies_;
};

void run_winograd_conv3d(const std::filesystem::path& input, const std::filesystem::path& output,
                         Leftovers* leftovers) {
    runtime::Gpu gpu;
    const runtime::SafetensorsFile file(input);
    Inputs inputs(gpu, file);
    const runtime::TensorView x = inputs.view("x");
    const runtime::TensorView weight = inputs.view("weight");
    const runtime::TensorView bias = inputs.view("bias");
    const bool normalize = file.find("rms_eps") != nullptr;
    const float eps = normalize ? read_scalar(file, "rms_eps") : 0.0f;
    const bool fp32 =
        file.find("fp32_transform") != nullptr && read_scalar(file, "fp32_transform") != 0.0f;
    if (x.rank != 4) {
        throw Error(input.string() + ": x must be F16 [F, H, W, C], not " + x.describe());
    }

    const kernels::WinogradKernels kernels(gpu);
    const kernels::WinogradConv3d conv(
        gpu, kernels, weight, bias,
        kernels::WinogradConv3d::Options{kernels::ChannelPlacement::plain(), 0, fp32,
                                         normalize ? std::optional<float>(eps) : std::nullopt},
        "kernel run");
    const kernels::VolumeShape shape{x.dim(0), x.dim(1), x.dim(2), x.dim(3)};
    const kernels::VolumeShape out_shape = conv.output_shape(shape);
    const kernels::WinogradConv3d::Bands bands = conv.bands(shape, std::size_t{256} << 20);
    kernels::WinogradScratch scratch;
    scratch.transformed = gpu.new_buffer(bands.transformed_bytes, runtime::Storage::gpu_only,
                                         runtime::Residency::activations, "transformed input");
    scratch.product = gpu.new_buffer(bands.product_bytes, runtime::Storage::gpu_only,
                                     runtime::Residency::activations, "product");
    if (normalize) {
        scratch.normalized =
            gpu.new_buffer(conv.normalized_bytes(shape, bands.rows), runtime::Storage::gpu_only,
                           runtime::Residency::activations, "normalized rows");
    }
    runtime::Buffer out =
        gpu.new_buffer(static_cast<std::size_t>(out_shape.elements()) * 2, runtime::Storage::shared,
                       runtime::Residency::activations, "out");
    const std::vector<std::int64_t> extents = {out_shape.frames, out_shape.height, out_shape.width,
                                               out_shape.channels};
    const runtime::TensorView y = runtime::view(out, runtime::DType::f16, extents);

    runtime::CommandBuffer commands =
        gpu.begin(std::string("kernel ") + std::string(kWinogradConv3d));
    conv.prepare(commands);
    conv.encode(commands, x, y, nullptr, scratch, bands.rows);
    gpu.wait(gpu.commit(commands));

    const runtime::TensorData result[] = {
        {"out", runtime::DType::f16, extents, out.bytes().read()},
    };
    runtime::write_safetensors(output, leftovers, result);
}

}  // namespace

std::span<const std::string_view> kernel_run_names() noexcept { return kNames; }

void run_kernel(std::string_view name, const std::filesystem::path& input,
                const std::filesystem::path& output, Leftovers* leftovers) {
    if (name == kRmsNormWeighted) {
        run_rms_norm(input, output, leftovers);
        return;
    }
    if (name == kWinogradConv3d) {
        run_winograd_conv3d(input, output, leftovers);
        return;
    }
    std::string known;
    for (const std::string_view candidate : kNames) {
        known += (known.empty() ? "" : ", ") + std::string(candidate);
    }
    throw Error("no kernel named " + std::string(name) + "; the kernels are: " + known);
}

}  // namespace kinomtl::dev
