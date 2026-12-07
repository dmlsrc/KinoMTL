// The image kernel family (image.metal) on the host: a decoded still image (media/image_reader.hpp)
// into the conv VAE encoder's input for image conditioning, and a reference video's decoded frames
// (media/video_reader.hpp) into its input for an HDR conversion.
#pragma once

#include <cstdint>
#include <optional>

#include "engine/kernels/hdr.hpp"
#include "engine/kernels/image.h"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// The cover resize and center crop of a source_width x source_height image to width x height:
// scale = max(height / source_height, width / source_width) and each resized side
// ceil(side * scale), in IEEE double, so the resized image covers the target, sometimes by a pixel
// more than the scale suggests; the crop's corner half the excess, floored; and the resize's steps,
// the quotients source / resized in double, rounded to FP32.
struct CoverCrop {
    std::int64_t resized_width = 0;
    std::int64_t resized_height = 0;
    std::int64_t left = 0;
    std::int64_t top = 0;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
};
// Throws kinomtl::Error for a size that is not positive.
CoverCrop cover_crop(std::int64_t source_width, std::int64_t source_height, std::int64_t width,
                     std::int64_t height);

// How a reference video's frames fill a stage's size.
enum class ReferenceFit {
    pad,   // inside it without upscaling, then padded below and to the right
    crop,  // cover-resized and center-cropped as an image is (cover_crop): every pixel the video's
};

// A reference frame's resize and placement in a stage of width x height. A pad takes the frame as
// it is when it fits; otherwise scale = min(height / frame height, width / frame width) and each
// resized side max(1, side * scale rounded half to even), in IEEE double; the steps as
// cover_crop's; and the rows and columns past the resized frame mirror it about its last row and
// column when both pads are shorter than the resized sides, and repeat them otherwise. A crop is
// cover_crop's.
struct ReferenceGeometry {
    std::int64_t resized_width = 0;
    std::int64_t resized_height = 0;
    std::int64_t left = 0;  // a crop's corner in the resized frame; 0 for a pad
    std::int64_t top = 0;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    bool reflect = false;
};
// Throws kinomtl::Error for a size that is not positive.
ReferenceGeometry reference_geometry(std::int64_t frame_width, std::int64_t frame_height,
                                     std::int64_t width, std::int64_t height, ReferenceFit fit);

// Every pipeline of the family, built once before any timed work.
class ImageKernels {
   public:
    explicit ImageKernels(runtime::Gpu& gpu);

    runtime::Pipeline image_in;
    runtime::Pipeline image_in_exr;
    runtime::Pipeline reference_in;
    runtime::Pipeline lanczos_horizontal;
    runtime::Pipeline lanczos_vertical;
};

// The encoder's input from `pixels`, a decoded image's U8 [stored height, stored width, 4], RGBX
// with the top row first, shown through EXIF `orientation` (1 to 8): the image as shown,
// cover-resized and cropped to the output's size (cover_crop) with a bilinear resize (align corners
// false, edges clamped, rows first, in FP32), x / 255 mapped to 2 x - 1, and patchified by 4 into
// `output`, dense F16 [height / 4, width / 4, 48], whose channel c * 16 + dx * 4 + dy holds color c
// of row 4 y + dy, column 4 x + dx. Throws kinomtl::Error for views of another type or shape.
void encode_image_in(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                     const runtime::TensorView& pixels, int orientation,
                     const runtime::TensorView& output);

// The encoder's input for an HDR run from `pixels`, an EXR's samples as media::read_image reads
// them, F32 [stored height, stored width, 4] RGBX with the top row first: cover-resized and cropped
// as encode_image_in does it, then as ACEScct codes of what `authoring` says they hold (linear
// Rec.709 light through primaries_matrix to ACEScg, linear ACEScg light, or ACEScct codes as they
// are), mapped to 2 x - 1 and patchified as encode_image_in writes them. Throws kinomtl::Error for
// views of another type or shape.
void encode_image_in_exr(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                         const runtime::TensorView& pixels, HdrAuthoring authoring,
                         const runtime::TensorView& output);

// The encoder's input for an HDR conversion from one decoded reference frame, `frame`, an
// rgba8_uint texture over its BGRA codes (media::VideoReader): the codes as x / 255, as `working`,
// the adapter's working signal, takes them (LogC3 the codes as they are; ACEScct the sRGB EOTF,
// primaries_matrix to ACEScg and the ACEScct curve, each source pixel before the resize), or
// without one the codes as they are, as an SDR image is encoded (a frozen video's frames), fitted
// to the output's size as `fit` says
// (reference_geometry) with encode_image_in's bilinear resize, mapped to 2 x - 1 and patchified as
// encode_image_in writes them into `output`, dense F16 [height / 4, width / 4, 48]: one frame of
// the encoder's [F, height / 4, width / 4, 48]. Throws kinomtl::Error for views of another type or
// shape.
void encode_reference_in(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                         const runtime::Texture& frame, std::optional<HdrWorking> working,
                         ReferenceFit fit, const runtime::TensorView& output);

// Antialiased Lanczos-3 for an SDR clip. All frames of a stage share the per-axis coefficients
// and one frame of intermediate storage. A fit that only crops or pads reads pixels directly.
class ReferenceLanczos {
   public:
    ReferenceLanczos(runtime::Gpu& gpu, std::uint32_t frame_width, std::uint32_t frame_height,
                     std::int64_t width, std::int64_t height, ReferenceFit fit);
    void encode(const ImageKernels& kernels, runtime::CommandBuffer& commands,
                const runtime::Texture& frame, const runtime::TensorView& output) const;

   private:
    ReferenceFit fit_;
    image::LanczosParams params_{};
    runtime::Buffer x_taps_, y_taps_, intermediate_;
};

}  // namespace kinomtl::kernels
