// Decoded frames as images to look at: a new directory of 8-bit sRGB PNGs through ImageIO,
// frame_000000.png onward (six digits, or as many as the last frame's number needs), and a
// manifest.json, schema version 1, that describes them. Each value is
// round(clamp((x + 1) / 2, 0, 1) * 255) of the decoder's [-1, 1] frame, halves rounded up as a
// cast of v * 255 + 0.5 rounds them. The directory is written beside its destination as a partial,
// NAME.partial-HEX, and moved there only when finish() has written every frame and the manifest
// (StagedFile). A sequence destroyed before then keeps its partial with the frames that every
// append() so far wrote, each a whole image, for they are still of use; with none, it leaves
// nothing.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/staged_file.hpp"

namespace kinomtl::media {

// Frame `index`'s file name in a sequence of `frame_count`: frame_000000.EXTENSION onward, six
// digits, or as many as the last frame's number needs.
std::string frame_file_name(std::int64_t index, std::int64_t frame_count,
                            std::string_view extension);
// The digits of a sequence's frame numbers, at least six.
int frame_digits(std::int64_t frame_count);

class PngSequence {
   public:
    // A sequence of `frame_count` frames of `width` x `height` at `rate`, for `directory`, which
    // must not exist, staged as registered with `leftovers`. Throws kinomtl::Error if it does, or
    // for sizes that are not positive.
    PngSequence(const std::filesystem::path& directory, Leftovers* leftovers, std::int64_t width,
                std::int64_t height, std::int64_t frame_count, FrameRate rate);
    PngSequence(const PngSequence&) = delete;
    PngSequence& operator=(const PngSequence&) = delete;
    ~PngSequence();

    // Writes the next frames, dense F16 [n, height, width, 3] in the decoder's [-1, 1] that the
    // CPU can read, as PNGs, encoding them in parallel. Throws kinomtl::Error for frames of
    // another type or shape, more frames than the sequence holds, or an image that cannot be
    // written.
    void append(const runtime::TensorView& frames);
    // Writes the manifest and moves the directory into place. Throws kinomtl::Error unless every
    // frame has been written, or if something now exists at the destination.
    void finish();

    std::int64_t written() const noexcept { return written_; }

    // Frame `index`'s file name in a sequence of `frame_count`: frame_000000.png onward.
    static std::string file_name(std::int64_t index, std::int64_t frame_count);
    // The manifest for such a sequence, its keys sorted, two-space indented.
    static std::string manifest(std::int64_t width, std::int64_t height, std::int64_t frame_count,
                                FrameRate rate);

   private:
    StagedFile staged_;
    std::int64_t width_;
    std::int64_t height_;
    std::int64_t frame_count_;
    FrameRate rate_;
    std::int64_t written_ = 0;
};

}  // namespace kinomtl::media
