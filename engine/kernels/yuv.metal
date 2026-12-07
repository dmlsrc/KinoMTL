// The decoder's frames into the encoder's YUV: BT.709 Y'CbCr, 10 bits, video range, 4:2:0, as
// x420 stores it (x420.h, which also sites and filters the chroma).
//
// A frame as shown is clip((x + 1) / 2) of the decoder's output, taken as R'G'B' already in
// BT.709's transfer: the conversion is the matrix alone.
#include <metal_stdlib>

#include "engine/kernels/x420.h"
#include "engine/kernels/yuv.h"

using namespace metal;
using namespace kinomtl::kernels::yuv;

// The decoder's pixels as shown.
struct Shown {
    const device half* rgb;

    float3 operator()(uint pixel) const {
        const uint index = pixel * 3u;
        const float3 value =
            float3(float(rgb[index]), float(rgb[index + 1]), float(rgb[index + 2]));
        return clamp((value + 1.0f) * 0.5f, 0.0f, 1.0f);
    }
};

// One thread per 2x2 block of luma, which shares one chroma sample.
[[kernel]] void kinomtl_rgb_to_x420(const device half* rgb [[buffer(kX420Rgb)]],
                                    constant X420Params& p [[buffer(kX420Params)]],
                                    texture2d<ushort, access::write> luma [[texture(kX420Luma)]],
                                    texture2d<ushort, access::write> chroma
                                    [[texture(kX420Chroma)]],
                                    uint2 block [[thread_position_in_grid]]) {
    if (block.x >= p.width / 2u || block.y >= p.height / 2u) {
        return;
    }
    write_x420_block(Shown{rgb}, kBt709YCbCr, block, p.width, luma, chroma);
}
