// A decoded still image into the conv VAE encoder's input:
//
//   1. the image as shown: the stored RGBX read through its EXIF orientation
//   2. x = f32(code) / 255, a division
//   3. the cover resize: bilinear, align corners false, edges clamped, no antialiasing, rows first,
//      in FP32; each coordinate f32(f32(f32(i) + 0.5) * step) - 0.5, clamped to the source, and
//      each blend a * (1 - w) + b * w with its products and its sum rounded apart, as MLX's
//      separate operations round them; skipped when the size already matches
//   4. the crop's rectangle of the resized image
//   5. 2 x - 1, rounded once to FP16
//   6. patchified by 4: channel c * 16 + dx * 4 + dy of patch (y, x) holds color c of row
//      4 y + dy, column 4 x + dx, as the encoder's first step packs it
//
// One thread per patch writes its 48 values together.
//
// kinomtl_image_in_exr does the same for an EXR's float samples (media/image_reader.hpp), which an
// HDR run's encoder takes as ACEScct codes: the stored samples, with no orientation and no
// division, resized and cropped as above, then, for linear light, the matrix to ACEScg and the
// ACEScct curve (transfer.h), which takes negative light as black; ACEScct codes pass as they are.
// Then 2 x - 1, rounded once to FP16, and patchified, as above.
//
// kinomtl_reference_in does it for one decoded frame of an HDR conversion's reference video, read
// from an rgba8_uint texture over its BGRA codes (media/video_reader.hpp): each source pixel's
// codes as x / 255, for LTX-2.5's ACEScct adapter through the sRGB EOTF, the matrix to ACEScg and
// the ACEScct curve, each source pixel before the resize; the
// resize as above, to the fit's size; a pad's rows and columns past the resized frame mirrored
// about its last row and column, or repeated, and a crop's rectangle; then 2 x - 1, rounded once to
// FP16, and patchified, as above.
#include <metal_stdlib>

#include "engine/kernels/image.h"
#include "engine/kernels/transfer.h"

using namespace metal;
using namespace kinomtl::kernels::image;

// Pixel (row, column) of the image as shown, from the stored pixels, in [0, 1].
static float3 shown(const device uchar4* pixels, constant ImageInParams& p, uint row, uint column) {
    const uint last_row = p.stored_height - 1u;
    const uint last_column = p.stored_width - 1u;
    uint r = row;
    uint c = column;
    switch (p.orientation) {
        case 2u:  // mirrored
            c = last_column - column;
            break;
        case 3u:  // rotated 180
            r = last_row - row;
            c = last_column - column;
            break;
        case 4u:  // mirrored vertically
            r = last_row - row;
            break;
        case 5u:  // transposed
            r = column;
            c = row;
            break;
        case 6u:  // rotated 90 clockwise: transposed, then mirrored
            r = last_row - column;
            c = row;
            break;
        case 7u:  // transverse: transposed, then rotated 180
            r = last_row - column;
            c = last_column - row;
            break;
        case 8u:  // rotated 90 counterclockwise: transposed, then mirrored vertically
            r = column;
            c = last_column - row;
            break;
        default:
            break;
    }
    const uchar4 code = pixels[r * p.stored_width + c];
    return float3(float(code.x), float(code.y), float(code.z)) / 255.0f;
}

// One output coordinate's two source taps and the second's weight.
struct Taps {
    uint first;
    uint second;
    float weight;
};

static Taps taps(uint index, float step, uint extent) {
    float y = float(index) + 0.5f;
    y = y * step;
    y = y - 0.5f;
    y = clamp(y, 0.0f, float(extent - 1u));
    const float lower = floor(y);
    Taps t;
    t.first = uint(lower);
    t.second = min(t.first + 1u, extent - 1u);
    t.weight = y - lower;
    return t;
}

static float3 blend(float3 a, float3 b, float weight) {
    const float3 kept = a * (1.0f - weight);
    const float3 taken = b * weight;
    return kept + taken;
}

[[kernel]] void kinomtl_image_in(const device uchar4* pixels [[buffer(kImageInPixels)]],
                                 device half* output [[buffer(kImageInOutput)]],
                                 constant ImageInParams& p [[buffer(kImageInParams)]],
                                 uint2 patch [[thread_position_in_grid]]) {
    const uint columns = p.width / 4u;
    if (patch.x >= columns || patch.y >= p.height / 4u) {
        return;
    }
    const bool resized = p.resized_width != p.source_width || p.resized_height != p.source_height;
    half values[48];
    for (uint dy = 0u; dy < 4u; ++dy) {
        const uint row = p.top + patch.y * 4u + dy;
        const Taps rows = taps(row, p.scale_y, p.source_height);
        for (uint dx = 0u; dx < 4u; ++dx) {
            const uint column = p.left + patch.x * 4u + dx;
            float3 value;
            if (!resized) {
                value = shown(pixels, p, row, column);
            } else {
                const Taps cols = taps(column, p.scale_x, p.source_width);
                const float3 left = blend(shown(pixels, p, rows.first, cols.first),
                                          shown(pixels, p, rows.second, cols.first), rows.weight);
                const float3 right = blend(shown(pixels, p, rows.first, cols.second),
                                           shown(pixels, p, rows.second, cols.second), rows.weight);
                value = blend(left, right, cols.weight);
            }
            const float3 doubled = 2.0f * value;
            const float3 centered = doubled - 1.0f;
            for (uint c = 0u; c < 3u; ++c) {
                values[c * 16u + dx * 4u + dy] = half(centered[c]);
            }
        }
    }
    device half* out = output + (patch.y * columns + patch.x) * 48u;
    for (uint i = 0u; i < 48u; ++i) {
        out[i] = values[i];
    }
}

// An EXR's stored pixel (row, column).
static float3 stored(const device float4* pixels, constant ExrInParams& p, uint row, uint column) {
    return pixels[row * p.stored_width + column].rgb;
}

[[kernel]] void kinomtl_image_in_exr(const device float4* pixels [[buffer(kExrInPixels)]],
                                     device half* output [[buffer(kExrInOutput)]],
                                     constant ExrInParams& p [[buffer(kExrInParams)]],
                                     uint2 patch [[thread_position_in_grid]]) {
    const uint columns = p.width / 4u;
    if (patch.x >= columns || patch.y >= p.height / 4u) {
        return;
    }
    const bool resized = p.resized_width != p.stored_width || p.resized_height != p.stored_height;
    const float3x3 to_acescg = float3x3(float3(p.m00, p.m10, p.m20), float3(p.m01, p.m11, p.m21),
                                        float3(p.m02, p.m12, p.m22));
    half values[48];
    for (uint dy = 0u; dy < 4u; ++dy) {
        const uint row = p.top + patch.y * 4u + dy;
        const Taps rows = taps(row, p.scale_y, p.stored_height);
        for (uint dx = 0u; dx < 4u; ++dx) {
            const uint column = p.left + patch.x * 4u + dx;
            float3 value;
            if (!resized) {
                value = stored(pixels, p, row, column);
            } else {
                const Taps cols = taps(column, p.scale_x, p.stored_width);
                const float3 left = blend(stored(pixels, p, rows.first, cols.first),
                                          stored(pixels, p, rows.second, cols.first), rows.weight);
                const float3 right =
                    blend(stored(pixels, p, rows.first, cols.second),
                          stored(pixels, p, rows.second, cols.second), rows.weight);
                value = blend(left, right, cols.weight);
            }
            const float3 codes =
                p.signal == kExrInAcescct ? value : linear_to_acescct(to_acescg * value);
            const float3 doubled = 2.0f * codes;
            const float3 centered = doubled - 1.0f;
            for (uint c = 0u; c < 3u; ++c) {
                values[c * 16u + dx * 4u + dy] = half(centered[c]);
            }
        }
    }
    device half* out = output + (patch.y * columns + patch.x) * 48u;
    for (uint i = 0u; i < 48u; ++i) {
        out[i] = values[i];
    }
}

// A reference frame's source pixel (row, column) as the encoder takes it: its codes, stored B, G,
// R, A, as x / 255, converted to ACEScct for the ACEScct adapter.
static float3 reference_pixel(texture2d<uint, access::read> frame, bool acescct, float3x3 to_acescg,
                              uint row, uint column) {
    const uint4 code = frame.read(uint2(column, row));
    const float3 x = float3(float(code.z), float(code.y), float(code.x)) / 255.0f;
    return acescct ? linear_to_acescct(to_acescg * srgb_to_linear(x)) : x;
}

// A padded output index's index in a resized side of `extent`: itself within it, and past it the
// index mirrored about the side's last, or the last.
static uint padded(uint index, uint extent, bool reflect) {
    if (index < extent) {
        return index;
    }
    return reflect && extent > 1u ? 2u * extent - 2u - index : extent - 1u;
}

// Separable Lanczos-3 in decoded SDR code space. The tables are normalized once per stage.
[[kernel]] void kinomtl_reference_lanczos_horizontal(
    texture2d<uint, access::read> frame [[texture(kLanczosFrame)]],
    const device LanczosTap* taps [[buffer(kLanczosTaps)]],
    device packed_float3* intermediate [[buffer(kLanczosIntermediate)]],
    constant LanczosParams& p [[buffer(kLanczosParams)]], uint2 xy [[thread_position_in_grid]]) {
    if (xy.x >= p.columns || xy.y >= p.frame_height) {
        return;
    }
    const device LanczosTap* window = taps + size_t(xy.x) * p.x_taps;
    float3 rgb = 0.0f;
    for (uint k = 0; k < p.x_taps; ++k) {
        const LanczosTap tap = window[k];
        rgb += tap.weight * float3(frame.read(uint2(tap.index, xy.y)).zyx);
    }
    intermediate[size_t(xy.y) * p.columns + xy.x] = packed_float3(rgb);
}

[[kernel]] void kinomtl_reference_lanczos_vertical(
    const device LanczosTap* taps [[buffer(kLanczosTaps)]],
    const device packed_float3* intermediate [[buffer(kLanczosIntermediate)]],
    constant LanczosParams& p [[buffer(kLanczosParams)]],
    device half* output [[buffer(kLanczosOutput)]], uint2 patch [[thread_position_in_grid]]) {
    if (patch.x >= p.width / 4u || patch.y >= p.height / 4u) {
        return;
    }
    device half* out = output + (size_t(patch.y) * (p.width / 4u) + patch.x) * 48u;
    for (uint dy = 0; dy < 4; ++dy) {
        const uint y = padded(patch.y * 4u + dy, p.rows, p.reflect != 0u);
        const device LanczosTap* window = taps + size_t(y) * p.y_taps;
        for (uint dx = 0; dx < 4; ++dx) {
            const uint x = padded(patch.x * 4u + dx, p.columns, p.reflect != 0u);
            float3 rgb = 0.0f;
            for (uint k = 0; k < p.y_taps; ++k) {
                const LanczosTap tap = window[k];
                rgb += tap.weight * float3(intermediate[size_t(tap.index) * p.columns + x]);
            }
            const half3 centered = half3(2.0f * saturate(rgb / 255.0f) - 1.0f);
            for (uint c = 0; c < 3; ++c) {
                out[c * 16u + dx * 4u + dy] = centered[c];
            }
        }
    }
}

[[kernel]] void kinomtl_reference_in(texture2d<uint, access::read> frame
                                     [[texture(kReferenceInFrame)]],
                                     device half* output [[buffer(kReferenceInOutput)]],
                                     constant ReferenceInParams& p [[buffer(kReferenceInParams)]],
                                     uint2 patch [[thread_position_in_grid]]) {
    const uint columns = p.width / 4u;
    if (patch.x >= columns || patch.y >= p.height / 4u) {
        return;
    }
    const bool resized = p.resized_width != p.frame_width || p.resized_height != p.frame_height;
    const bool reflect = p.reflect != 0u;
    const bool acescct = p.signal == kReferenceInAcescct;
    const float3x3 to_acescg = float3x3(float3(p.m00, p.m10, p.m20), float3(p.m01, p.m11, p.m21),
                                        float3(p.m02, p.m12, p.m22));
    half values[48];
    for (uint dy = 0u; dy < 4u; ++dy) {
        const uint row = padded(p.top + patch.y * 4u + dy, p.resized_height, reflect);
        const Taps rows = taps(row, p.scale_y, p.frame_height);
        for (uint dx = 0u; dx < 4u; ++dx) {
            const uint column = padded(p.left + patch.x * 4u + dx, p.resized_width, reflect);
            float3 value;
            if (!resized) {
                value = reference_pixel(frame, acescct, to_acescg, row, column);
            } else {
                const Taps cols = taps(column, p.scale_x, p.frame_width);
                const float3 left =
                    blend(reference_pixel(frame, acescct, to_acescg, rows.first, cols.first),
                          reference_pixel(frame, acescct, to_acescg, rows.second, cols.first),
                          rows.weight);
                const float3 right =
                    blend(reference_pixel(frame, acescct, to_acescg, rows.first, cols.second),
                          reference_pixel(frame, acescct, to_acescg, rows.second, cols.second),
                          rows.weight);
                value = blend(left, right, cols.weight);
            }
            const float3 doubled = 2.0f * value;
            const float3 centered = doubled - 1.0f;
            for (uint c = 0u; c < 3u; ++c) {
                values[c * 16u + dx * 4u + dy] = half(centered[c]);
            }
        }
    }
    device half* out = output + (patch.y * columns + patch.x) * 48u;
    for (uint i = 0u; i < 48u; ++i) {
        out[i] = values[i];
    }
}
