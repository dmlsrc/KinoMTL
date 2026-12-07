#include "engine/models/ltx2/video_decoding.hpp"

#include <algorithm>
#include <string>

#include "engine/runtime/process.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Buffer;
using runtime::DType;

constexpr Require require("LTX video decoder: ");

}  // namespace

runtime::Buffer latent_statistics(runtime::Gpu& gpu, const kernels::ValueKernels& values,
                                  runtime::CommandBuffer& commands,
                                  const runtime::SafetensorsFile& file, int channels) {
    const std::string prefix =
        runtime::first_prefix(file,
                              {"vae.per_channel_statistics.", "vae_decoder.per_channel_statistics.",
                               "per_channel_statistics."},
                              "mean-of-means");
    require(!prefix.empty(), file.path().string() + " has no per-channel latent statistics");
    Buffer buffer =
        gpu.new_buffer(2 * static_cast<std::size_t>(channels) * sizeof(float),
                       runtime::Storage::shared, runtime::Residency::weights, "latent statistics");
    std::size_t offset = 0;
    for (const char* name : {"std-of-means", "mean-of-means"}) {
        const runtime::TensorInfo& info = file.tensor(prefix + name);
        require(
            info.shape == std::vector<std::int64_t>{channels} &&
                (info.dtype == DType::bf16 || info.dtype == DType::f16 || info.dtype == DType::f32),
            prefix + name + " must be BF16, F16 or F32 [" + std::to_string(channels) + "]");
        // The binding goes with this scope; the runtime keeps it until `commands` has run.
        const runtime::BoundTensor bound(gpu, file, info);
        kernels::encode_map(values, commands, bound.view,
                            runtime::view(buffer, DType::f32, {channels}, offset));
        offset += static_cast<std::size_t>(channels) * sizeof(float);
    }
    return buffer;
}

std::size_t decode_memory_budget(const runtime::Gpu& gpu, std::optional<std::size_t> chosen) {
    if (chosen) {
        return *chosen;
    }
    // The owner's rule: memory may grow until the machine has 4 GiB left without swapping.
    constexpr std::uint64_t kMargin = std::uint64_t{4} << 30;
    const std::uint64_t reclaimable = runtime::reclaimable_memory();
    const std::uint64_t system = reclaimable > kMargin ? reclaimable - kMargin : 0;
    const std::size_t limit = gpu.recommended_working_set();
    const std::size_t allocated = gpu.allocated_size();
    const std::uint64_t device = limit > allocated ? limit - allocated : 0;
    return static_cast<std::size_t>(std::min(system, device));
}

}  // namespace kinomtl::ltx2
