// The YUV kernel family's shared header: argument-table slots and parameters that yuv.metal and
// its host code both use. Every field is a 4-byte scalar, so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace yuv {

// Slots of kinomtl_rgb_to_x420.
enum X420Slot : unsigned int {
    kX420Rgb = 0,  // F16 [H][W][3]: the decoder's RGB in [-1, 1]
    kX420Params = 1,
};

// Its texture slots: the planes of a 10-bit 4:2:0 frame.
enum X420Texture : unsigned int {
    kX420Luma = 0,    // R16Uint, W x H
    kX420Chroma = 1,  // RG16Uint, W / 2 x H / 2: Cb, then Cr
};

struct X420Params {
    unsigned int width;   // W, even
    unsigned int height;  // H, even
};

}  // namespace yuv
}  // namespace kernels
}  // namespace kinomtl
