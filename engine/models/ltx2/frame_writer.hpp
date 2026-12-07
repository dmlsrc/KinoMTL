// The sink of a decode's frames: a safetensors file of them, an HEVC MP4, a directory of PNGs,
// any of them, in order, with the device's allocation sampled as they arrive; or an HDR run's: its
// BT.2100 HLG MP4, its EXR frames and, on request, its PQ HEIC frames, which appear together.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include "engine/kernels/hdr.hpp"
#include "engine/media/audio_samples.hpp"
#include "engine/media/hdr_frames.hpp"
#include "engine/media/png_sequence.hpp"
#include "engine/media/video_writer.hpp"
#include "engine/models/ltx2/video_decoding.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"

namespace kinomtl::ltx2 {

class FrameWriter : public ltx2::FrameSink {
   public:
    // Any writer may be null. With EXR or HEIC frames, the outputs but the frames file and the
    // PNGs appear together when finished, or none of them (StagedFile::publish_all).
    FrameWriter(runtime::Gpu& gpu, std::unique_ptr<runtime::SafetensorsWriter> file,
                std::unique_ptr<media::VideoWriter> video,
                std::unique_ptr<media::PngSequence> pngs = nullptr,
                std::unique_ptr<media::HdrFrames> exr = nullptr,
                std::unique_ptr<media::HdrFrames> heic = nullptr);

    // Throws kinomtl::Error for frames out of order.
    void consume(const runtime::TensorView& frames, std::int64_t first_frame) override;
    // Finishes every output.
    void finish();

    std::int64_t written() const noexcept { return written_; }
    std::size_t peak() const noexcept { return peak_; }

   private:
    runtime::Gpu& gpu_;
    std::unique_ptr<runtime::SafetensorsWriter> file_;
    std::unique_ptr<media::VideoWriter> video_;
    std::unique_ptr<media::PngSequence> pngs_;
    std::unique_ptr<media::HdrFrames> exr_;
    std::unique_ptr<media::HdrFrames> heic_;
    std::int64_t written_ = 0;
    std::size_t peak_ = 0;
};

// An HDR run's outputs: its working signal, what its EXR frames hold, their directory, and the PQ
// HEIC frames' directory, empty for none.
struct HdrOutputs {
    kernels::HdrWorking working = kernels::HdrWorking::acescct;
    kernels::HdrAuthoring authoring = kernels::HdrAuthoring::srgb_linear;
    std::filesystem::path exr;
    std::filesystem::path heic;
};

// The outputs of a decode's frames, each path empty for none: a safetensors file of them, F16
// [count, height, width, 3], an HEVC MP4 with `audio` as its track when there is one, and a
// directory of PNGs. With `hdr`, the MP4 is BT.2100 HLG, optional frame sequences are EXR, and the
// PNGs refused, for they would show the run's codes as SDR.
struct FrameOutputs {
    std::filesystem::path frames;
    std::filesystem::path video;
    std::filesystem::path pngs;
    Leftovers* leftovers = nullptr;
    std::int64_t count = 0;
    std::int64_t width = 0;
    std::int64_t height = 0;
    FrameRate rate;
    std::optional<double> quality;  // the encoder's, its default when unset
    const media::AudioSamples* audio = nullptr;
    std::optional<HdrOutputs> hdr;
    // The decoder that made the frames, as the frames file names it.
    std::string decoder = "LTX conv video decoder";
    // The frames file's metadata beyond the producer, decoder, range and layout it always states.
    std::map<std::string, std::string, std::less<>> metadata;
};

// A FrameWriter over the outputs `outputs` names, each opened in turn. Throws kinomtl::Error for
// an HDR run with PNGs or an HDR frame sequence without an EXR directory.
FrameWriter open_frame_writer(runtime::Gpu& gpu, const FrameOutputs& outputs);

}  // namespace kinomtl::ltx2
