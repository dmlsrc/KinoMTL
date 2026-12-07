// A frame's R'G'B' into the planes of an x420 pixel buffer through Metal textures, for Metal
// sources only: the yuv and hdr families' writer. hlg_x420.h packs each 2x2 block, its codes and
// its chroma siting.
#pragma once

#include <metal_stdlib>

#include "engine/kernels/hlg_x420.h"

// Writes block `block`, two pixels by two, of a frame `width` pixels wide: its four luma codes and
// its chroma sample. shown(p) is the R'G'B' in [0, 1] of the frame's pixel p, counted along the
// rows from the top left.
template <typename Shown>
inline void write_x420_block(Shown shown, YCbCrMatrix matrix, uint2 block, uint width,
                             metal::texture2d<ushort, metal::access::write> luma,
                             metal::texture2d<ushort, metal::access::write> chroma) {
    const uint x = block.x * 2u;
    const uint y = block.y * 2u;
    const uint left = metal::max(x, 1u) - 1u;
    const uint row0 = y * width;
    const uint row1 = row0 + width;
    const X420Block codes =
        x420_block(shown(row0 + left), shown(row0 + x), shown(row0 + x + 1u), shown(row1 + left),
                   shown(row1 + x), shown(row1 + x + 1u), matrix);
    luma.write(ushort4(codes.luma.x), uint2(x, y));
    luma.write(ushort4(codes.luma.y), uint2(x + 1u, y));
    luma.write(ushort4(codes.luma.z), uint2(x, y + 1u));
    luma.write(ushort4(codes.luma.w), uint2(x + 1u, y + 1u));
    chroma.write(ushort4(codes.chroma.x, codes.chroma.y, 0, 0), block);
}
