// What LTX's video decoders share, the conv one and the diffusion one: the latent's per-channel
// statistics, a temporal tile of a decode, the sink their frames go to, and the memory a decode
// may take.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "engine/kernels/values.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// The video VAE's per-channel latent statistics in `file` (an LTX-2.3 checkpoint, whose keys are
// under "vae.", or a VAE file, whose keys have no prefix) in a new buffer, F32 [2, channels]:
// the std, then the mean, as the decoders denormalize with them and the upscaler normalizes. The
// GPU copies them from the file as `commands` runs. Throws kinomtl::Error when the file has none
// of `channels` values.
runtime::Buffer latent_statistics(runtime::Gpu& gpu, const kernels::ValueKernels& values,
                                  runtime::CommandBuffer& commands,
                                  const runtime::SafetensorsFile& file, int channels);

// One temporal tile of a decode: latent frames [latent_start, latent_end), decoded into frames
// that start at frame_start of the video, each with its blend weight.
struct TemporalTile {
    std::int64_t latent_start = 0;
    std::int64_t latent_end = 0;
    std::int64_t frame_start = 0;
    std::vector<float> weights;

    std::int64_t frames() const noexcept { return static_cast<std::int64_t>(weights.size()); }
};

// Receives decoded frames in order, as runs of consecutive frames: F16 [n, height, width, 3], RGB
// in the decoder's [-1, 1] range, in memory the CPU can read. The GPU work that wrote them has
// finished, and the view stays valid until consume() returns, which must first finish any GPU
// work of its own that reads it.
class FrameSink {
   public:
    virtual ~FrameSink() = default;
    virtual void consume(const runtime::TensorView& frames, std::int64_t first_frame) = 0;
};

// The bytes a decode's buffers may take: `chosen` when set; otherwise the owner's rule, what the
// system can still give without swapping less 4 GiB, and no more than the GPU's recommended
// working set leaves beside what `gpu` has allocated.
std::size_t decode_memory_budget(const runtime::Gpu& gpu, std::optional<std::size_t> chosen);

}  // namespace kinomtl::ltx2
