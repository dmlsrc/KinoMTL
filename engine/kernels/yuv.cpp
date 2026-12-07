#include "engine/kernels/yuv.hpp"

#include <cstdint>
#include <string>
#include <string_view>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/yuv.h"
#include "kinomtl/error.hpp"

namespace kinomtl::kernels {

namespace yv = yuv;

YuvKernels::YuvKernels(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("yuv");
    rgb_to_x420 = library.pipeline("kinomtl_rgb_to_x420");
}

X420Size checked_x420(std::string_view prefix, const runtime::TensorView& frame,
                      const runtime::Texture& luma, const runtime::Texture& chroma) {
    const Require require(prefix);
    require(frame.dtype == runtime::DType::f16 && frame.rank == 3 && frame.is_dense() &&
                frame.address != 0 && frame.address % 2 == 0 && frame.dim(2) == 3,
            "the frame must be dense F16 [H, W, 3], not " + frame.describe());
    const std::int64_t height = frame.dim(0);
    const std::int64_t width = frame.dim(1);
    require(width > 0 && height > 0 && width % 2 == 0 && height % 2 == 0,
            "4:2:0 needs an even width and height, not " + std::to_string(width) + "x" +
                std::to_string(height));
    u32(checked_product({width, height, 3}, "yuv frame elements"), "the RGB elements");
    require(luma.format() == runtime::PlaneFormat::r16_uint &&
                chroma.format() == runtime::PlaneFormat::rg16_uint,
            "x420 requires an R16Uint luma plane and an RG16Uint chroma plane");
    require(luma.width() == width && luma.height() == height,
            "the luma plane is " + std::to_string(luma.width()) + "x" +
                std::to_string(luma.height()) + ", not the frame's " + std::to_string(width) + "x" +
                std::to_string(height));
    require(chroma.width() == width / 2 && chroma.height() == height / 2,
            "the chroma plane is " + std::to_string(chroma.width()) + "x" +
                std::to_string(chroma.height()) + ", not half the frame's");
    return {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
}

void encode_rgb_to_x420(const YuvKernels& kernels, runtime::CommandBuffer& commands,
                        const runtime::TensorView& frame, const runtime::Texture& luma,
                        const runtime::Texture& chroma) {
    const X420Size size = checked_x420("yuv: ", frame, luma, chroma);
    const yv::X420Params params{size.width, size.height};
    constexpr std::uint32_t kSide = 16;
    commands.barrier();
    commands.bind(yv::kX420Rgb, frame.address);
    commands.bind_constant(yv::kX420Params, params);
    commands.bind_texture(yv::kX420Luma, luma);
    commands.bind_texture(yv::kX420Chroma, chroma);
    commands.dispatch(kernels.rgb_to_x420,
                      {groups(size.width / 2, kSide), groups(size.height / 2, kSide), 1},
                      {kSide, kSide, 1});
}

}  // namespace kinomtl::kernels
