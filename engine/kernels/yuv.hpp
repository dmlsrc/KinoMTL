// The YUV kernel family (yuv.metal) on the host: the decoder's RGB frames into BT.709 10-bit
// video-range 4:2:0 planes, written straight into a pixel buffer's IOSurface for the encoder.
#pragma once

#include <cstdint>
#include <string_view>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// Every pipeline of the family, built once before any timed work.
class YuvKernels {
   public:
    explicit YuvKernels(runtime::Gpu& gpu);

    runtime::Pipeline rgb_to_x420;
};

// Converts one frame, dense FP16 [H, W, 3] in the decoder's [-1, 1], into the planes of an x420
// pixel buffer: `luma` (r16_uint, W x H) and `chroma` (rg16_uint, W / 2 x H / 2). W and H must
// be even.
void encode_rgb_to_x420(const YuvKernels& kernels, runtime::CommandBuffer& commands,
                        const runtime::TensorView& frame, const runtime::Texture& luma,
                        const runtime::Texture& chroma);

// A frame's width and height, once the frame and the planes it is written into are checked as
// x420 conversions take them: `frame` dense F16 [H, W, 3] at an FP16 address, W and H even and
// positive, its elements countable in 32 bits, `luma` an r16_uint plane W x H and `chroma` an
// rg16_uint plane W / 2 x H / 2. Throws kinomtl::Error, its message led by `prefix`, otherwise.
struct X420Size {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};
X420Size checked_x420(std::string_view prefix, const runtime::TensorView& frame,
                      const runtime::Texture& luma, const runtime::Texture& chroma);

}  // namespace kinomtl::kernels
