// An HDR run's frames as stills: a new directory of OpenEXR frames (exr_file.hpp) or of 10-bit
// BT.2100 PQ HEIC frames through ImageIO, numbered as PngSequence numbers its PNGs, and a
// manifest.json, schema version 1, that declares what they hold. The hdr
// kernels (kernels/hdr.hpp) convert each decoded frame on the GPU into a staging buffer that the
// file writer reads in place:
//
//   EXR   half-float B, G and R in the authoring space (HdrAuthoring), ZIP-compressed, with the
//         chromaticities of its primaries and colorSpace "Linear sRGB", "ACEScg" or "ACEScct"
//   HEIC  16-bit PQ codes of BT.2020 light with 1.0 at 203 cd/m2, tagged BT.2100 PQ, which ImageIO
//         stores as 10-bit HEIC at lossy quality 0.95
//
// Frames are converted eight at a time and their files written in parallel. The directory is
// written beside its destination as a partial (StagedFile), and moved there by finish(), or by
// StagedFile::publish_all once complete() has written the manifest. Like PngSequence, a sequence
// destroyed unpublished keeps its partial with the frames every append() so far wrote, each a whole
// file; with none, it leaves nothing.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/kernels/hdr.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/staged_file.hpp"

namespace kinomtl::media {

class HdrFrames {
   public:
    enum class Format { exr, heic };

    // A sequence of `frame_count` frames of `width` x `height` at `rate`, decoded from codes of
    // `working`, an EXR holding `authoring`'s values, for `directory`, which must not exist,
    // staged as registered with `leftovers`. Throws kinomtl::Error if it does, or for sizes that
    // are not positive.
    HdrFrames(runtime::Gpu& gpu, Format format, const std::filesystem::path& directory,
              Leftovers* leftovers, std::int64_t width, std::int64_t height,
              std::int64_t frame_count, FrameRate rate, kernels::HdrWorking working,
              kernels::HdrAuthoring authoring);
    HdrFrames(const HdrFrames&) = delete;
    HdrFrames& operator=(const HdrFrames&) = delete;
    ~HdrFrames();

    // Writes the next frames, dense F16 [n, height, width, 3] on the GPU in the decoder's [-1, 1].
    // Throws kinomtl::Error for frames of another type or shape, more frames than the sequence
    // holds, or a file that cannot be written.
    void append(const runtime::TensorView& frames);
    // Writes the manifest. Throws kinomtl::Error unless every frame has been written.
    void complete();
    // complete(), then moves the directory into place; throws kinomtl::Error if something now
    // exists there.
    void finish();

    StagedFile& staged() noexcept { return staged_; }
    std::int64_t written() const noexcept { return written_; }

    // Frame `index`'s file name in a sequence of `frame_count`: frame_000000.exr or .heic onward.
    static std::string file_name(Format format, std::int64_t index, std::int64_t frame_count);
    // The manifest for such a sequence, its keys sorted, two-space indented.
    static std::string manifest(Format format, std::int64_t width, std::int64_t height,
                                std::int64_t frame_count, FrameRate rate,
                                kernels::HdrWorking working, kernels::HdrAuthoring authoring);

   private:
    runtime::Gpu& gpu_;
    kernels::HdrKernels kernels_;
    Format format_;
    StagedFile staged_;
    std::int64_t width_;
    std::int64_t height_;
    std::int64_t frame_count_;
    FrameRate rate_;
    kernels::HdrWorking working_;
    kernels::HdrAuthoring authoring_;
    std::vector<runtime::Buffer> staging_;  // a group's converted frames
    std::int64_t written_ = 0;
};

}  // namespace kinomtl::media
