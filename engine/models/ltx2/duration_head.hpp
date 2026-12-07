// LTX-2.5's duration head: the length of the shot a prompt implies, in seconds, from its text
// conditioning, the connectors' video and audio streams the transformer cross-attends to, or the
// audio stream alone; no latent. Apache Diffusers' LTX2DurationHead, ComfyUI's DurationHead: each
// stream through its input projection, plus its modality embedding; video's tokens, then audio's,
// as one sequence, unmasked, since the connectors give registers for padding; one learned query
// attending to them, PyTorch's packed in_proj and out_proj; a hidden layer with tanh GELU; one
// output, the log of the seconds. Every weight is held in F32, BF16 or F16 widened exactly, and
// every sum and function runs in F32 on the GPU.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"

namespace kinomtl::ltx2 {

// The head's widths: the tensors' shapes give all but the heads, which the file's config may
// name (num_pooler_heads) and otherwise are the reference's 4.
struct DurationHeadConfig {
    std::int64_t video_width = 4096;  // the video connector's
    std::int64_t audio_width = 2048;  // the audio connector's
    std::int64_t width = 256;         // the pooling attention's
    std::int64_t heads = 4;
    std::int64_t hidden = 256;  // the hidden layer's
};

struct DurationPrediction {
    double log_seconds = 0.0;  // the head's output
    double seconds = 0.0;      // its exponential
};

class DurationHead {
   public:
    // The head in `file`: its 15 tensors under duration_head., or under a name ending in
    // .duration_head., BF16, F16 or F32, of the shapes its widths give; a config in the file's
    // metadata, when there is one, must name the widths the tensors have and one query. Throws
    // kinomtl::Error naming what is wrong for a file without such a head. Its products run on
    // `products`, which must outlive it.
    DurationHead(runtime::Gpu& gpu, const kernels::ProductKernels& products,
                 const runtime::SafetensorsFile& file);
    DurationHead(const DurationHead&) = delete;
    DurationHead& operator=(const DurationHead&) = delete;
    ~DurationHead();

    // The prediction for one prompt: `video` [rows, video width] and `audio` [rows, audio width],
    // F16 or F32, dense on the GPU, of 1 to 4096 rows together; or `audio` alone, `video` an empty
    // view (rank 0), as text to audio predicts from the audio stream alone, whose tokens are then
    // the whole sequence. Waits for the GPU. Throws kinomtl::Error for streams that do not fit, or
    // a prediction that is not finite.
    DurationPrediction predict(const runtime::TensorView& video, const runtime::TensorView& audio);

    const DurationHeadConfig& config() const noexcept { return config_; }

    // Jobs that build every pipeline the head in `file` makes and runs on `products` for streams
    // of type `streams`, for runtime::run_concurrently or a runtime::PipelineBatch started before
    // it is made: its kernels', made and dropped, then its products'. Throws kinomtl::Error as
    // the constructor does for a file without a head.
    static std::vector<std::function<void()>> pipeline_builds(
        runtime::Gpu& gpu, const kernels::ProductKernels& products,
        const runtime::SafetensorsFile& file, runtime::DType streams);

   private:
    struct Parts;
    runtime::Gpu* gpu_;
    const kernels::ProductKernels* products_;
    DurationHeadConfig config_;
    std::unique_ptr<Parts> parts_;
};

// The bounds a prediction is clamped to, in seconds; KinoMTL's defaults.
struct DurationBounds {
    double min_seconds = 1.0;
    double max_seconds = 30.0;
};

// A prediction as frames: the seconds and the bounds as frame counts at the rate, rounded half to
// even; the count clamped to the bounds'; floored onto the VAE's 8k + 1 grid, and one step up
// when that falls under the lower bound's count and the step stays within the upper's. Bounds
// whose counts hold no 8k + 1 count give the nearer of the two around them, outside the bounds.
struct DurationFrames {
    std::int64_t frames = 0;
    bool clamped = false;  // the seconds lay outside the bounds
    bool outside = false;  // the bounds hold no 8k + 1 count
};

// Throws kinomtl::Error for seconds that are not finite and positive, a rate that is not
// positive, or bounds that are not finite, positive and ordered.
DurationFrames duration_frames(double seconds, FrameRate rate, const DurationBounds& bounds);

}  // namespace kinomtl::ltx2
