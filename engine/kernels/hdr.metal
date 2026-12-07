// An HDR run's decoded frames into what its outputs store. Every kernel reads the decoder's FP16
// frame, x in [-1, 1], as the working codes clip((x + 1) / 2, 0, 1), NaN as 0, and decodes them to
// working light in FP32: ACEScct to linear ACEScg (LTX-2.5), or LogC3 to linear Rec.709 (LTX-2.3's
// SDR-to-HDR adapter) (transfer.h). Then:
//
//   kinomtl_hdr_exr  an EXR frame's half floats, each row's B, G and R values in turn as an
//                    OpenEXR file stores them uncompressed: the light through the matrix, the
//                    ACEScct codes of that light, or the working codes themselves
//   kinomtl_hdr_pq   BT.2100 PQ codes, times 65535 and rounded: the light, its negative components
//                    clipped, through the matrix into BT.2020 display light over 10000 cd/m2,
//                    clipped again
//   kinomtl_hdr_hlg  BT.2100 HLG as 10-bit 4:2:0 BT.2020 Y'CbCr in an x420 pixel buffer's planes:
//                    the light through the matrix into BT.2020, then hlg_x420.h's HLG and
//                    packing, written through x420.h
//
// Both HDR video signals read working light 1.0 as BT.2408's HDR reference white, 203 cd/m2: PQ's
// matrix carries the scale to display light over 10000 cd/m2, and hlg_x420.h its own to L_W.
#include <metal_stdlib>

#include "engine/kernels/hdr.h"
#include "engine/kernels/transfer.h"
#include "engine/kernels/x420.h"

using namespace metal;
using namespace kinomtl::kernels::hdr;

// Pixel p's working codes.
static float3 working_codes(const device half* frame, uint pixel) {
    const uint index = pixel * 3u;
    const float3 x =
        float3(float(frame[index]), float(frame[index + 1u]), float(frame[index + 2u]));
    return clamp((x + 1.0f) * 0.5f, 0.0f, 1.0f);
}

static float3 working_light(float3 codes, uint working) {
    return working == kWorkingLogc3 ? logc3_to_linear(codes) : acescct_to_linear(codes);
}

// The matrix, row-major in the parameters, as MSL's column-major one.
static float3x3 columns(constant Matrix& m) {
    return float3x3(float3(m.m00, m.m10, m.m20), float3(m.m01, m.m11, m.m21),
                    float3(m.m02, m.m12, m.m22));
}

// Pixel p's PQ display light: its working light, negative components clipped, through the matrix,
// negative components clipped again.
static float3 display_light(const device half* frame, uint pixel, uint working,
                            constant Matrix& matrix) {
    const float3 light = max(working_light(working_codes(frame, pixel), working), 0.0f);
    return max(columns(matrix) * light, 0.0f);
}

// One thread per pixel.
[[kernel]] void kinomtl_hdr_exr(const device half* frame [[buffer(kExrFrame)]],
                                device half* output [[buffer(kExrOutput)]],
                                constant ExrParams& p [[buffer(kExrParams)]],
                                uint2 position [[thread_position_in_grid]]) {
    if (position.x >= p.width || position.y >= p.height) {
        return;
    }
    const float3 codes = working_codes(frame, position.y * p.width + position.x);
    float3 value = codes;
    if (p.encoding != kExrCodes) {
        value = columns(p.matrix) * working_light(codes, p.working);
        if (p.encoding == kExrAcescct) {
            value = linear_to_acescct(value);
        }
    }
    device half* row = output + position.y * 3u * p.width + position.x;
    row[0] = half(value.b);
    row[p.width] = half(value.g);
    row[2u * p.width] = half(value.r);
}

// One thread per pixel.
[[kernel]] void kinomtl_hdr_pq(const device half* frame [[buffer(kPqFrame)]],
                               device ushort* output [[buffer(kPqOutput)]],
                               constant PqParams& p [[buffer(kPqParams)]],
                               uint pixel [[thread_position_in_grid]]) {
    if (pixel >= p.pixels) {
        return;
    }
    const float3 codes =
        rint(pq_codes(display_light(frame, pixel, p.working, p.matrix)) * 65535.0f);
    device ushort* out = output + pixel * 3u;
    out[0] = ushort(codes.r);
    out[1] = ushort(codes.g);
    out[2] = ushort(codes.b);
}

// The HLG R'G'B' of the frame's pixels.
struct HlgShown {
    const device half* frame;
    float3x3 to_bt2020;
    uint working;

    float3 operator()(uint pixel) const {
        return hlg_from_source(working_light(working_codes(frame, pixel), working), to_bt2020);
    }
};

// One thread per 2x2 block of luma, which shares one chroma sample.
[[kernel]] void kinomtl_hdr_hlg(const device half* frame [[buffer(kHlgFrame)]],
                                constant HlgParams& p [[buffer(kHlgParams)]],
                                texture2d<ushort, access::write> luma [[texture(kHlgLuma)]],
                                texture2d<ushort, access::write> chroma [[texture(kHlgChroma)]],
                                uint2 block [[thread_position_in_grid]]) {
    if (block.x >= p.width / 2u || block.y >= p.height / 2u) {
        return;
    }
    write_x420_block(HlgShown{frame, columns(p.matrix), p.working}, kBt2020YCbCr, block, p.width,
                     luma, chroma);
}
