// The image kernel family's shared header: argument-table slots and parameters that image.metal
// and its host code both use. Every field is a 4-byte scalar, so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace image {

// Slots of kinomtl_image_in.
enum ImageInSlot : unsigned int {
    kImageInPixels = 0,  // U8 [stored height][stored width][4]: RGBX, the top row first
    kImageInOutput = 1,  // F16 [height / 4][width / 4][48]: patchified
    kImageInParams = 2,
};

struct ImageInParams {
    unsigned int stored_width;  // the image as stored
    unsigned int stored_height;
    unsigned int orientation;   // EXIF's 1 to 8
    unsigned int source_width;  // as shown, the orientation applied
    unsigned int source_height;
    unsigned int resized_width;  // the cover resize's size; the source's skips the resize
    unsigned int resized_height;
    unsigned int left;  // the crop's first column and row in the resized image
    unsigned int top;
    unsigned int width;  // the crop's size, the output's, multiples of 4
    unsigned int height;
    float scale_x;  // the resize's source step per output pixel, in FP32
    float scale_y;
};

// Slots of kinomtl_image_in_exr.
enum ExrInSlot : unsigned int {
    kExrInPixels = 0,  // F32 [stored height][stored width][4]: an EXR's RGBX, the top row first
    kExrInOutput = 1,  // F16 [height / 4][width / 4][48]: patchified
    kExrInParams = 2,
};

// What an EXR's samples hold (--hdr), and so how they become ACEScct codes.
enum ExrInSignal : unsigned int {
    kExrInLinear = 0,   // linear light: through the matrix, then the ACEScct curve
    kExrInAcescct = 1,  // ACEScct codes already
};

struct ExrInParams {
    unsigned int stored_width;
    unsigned int stored_height;
    unsigned int resized_width;  // the cover resize's size; the source's skips the resize
    unsigned int resized_height;
    unsigned int left;  // the crop's first column and row in the resized image
    unsigned int top;
    unsigned int width;  // the crop's size, the output's, multiples of 4
    unsigned int height;
    float scale_x;  // the resize's source step per output pixel, in FP32
    float scale_y;
    unsigned int signal;  // ExrInSignal
    // The matrix of linear light to ACEScg, row-major: m[r][c] is m_r_c.
    float m00, m01, m02;
    float m10, m11, m12;
    float m20, m21, m22;
};

// Slots of kinomtl_reference_in: one texture and two buffers.
enum ReferenceInSlot : unsigned int {
    kReferenceInFrame = 0,   // texture: a decoded frame, rgba8_uint over BGRA, the top row first
    kReferenceInOutput = 0,  // F16 [height / 4][width / 4][48]: the frame patchified
    kReferenceInParams = 1,
};

// What the encoder takes a reference frame's codes as, by the adapter's working signal.
enum ReferenceInSignal : unsigned int {
    kReferenceInCodes = 0,    // the codes as decoded: LTX-2.3's LogC3 adapter takes them so
    kReferenceInAcescct = 1,  // sRGB codes to ACEScct: LTX-2.5's ACEScct adapter
};

struct ReferenceInParams {
    unsigned int frame_width;  // the decoded frame
    unsigned int frame_height;
    unsigned int resized_width;  // the fit's resize; the frame's size skips the resize
    unsigned int resized_height;
    unsigned int left;  // a crop's first column and row in the resized frame; 0 for a pad
    unsigned int top;
    unsigned int width;  // the output's, multiples of 4
    unsigned int height;
    float scale_x;  // the resize's source step per output pixel, in FP32
    float scale_y;
    // A pad's rows and columns past the resized frame: 1 mirrors it about its last row and
    // column, 0 repeats them.
    unsigned int reflect;
    unsigned int signal;  // ReferenceInSignal
    // The matrix of linear Rec.709 light to ACEScg, row-major: m[r][c] is m_r_c.
    float m00, m01, m02;
    float m10, m11, m12;
    float m20, m21, m22;
};

// A normalized coefficient and its in-bounds pixel index along one axis.
struct LanczosTap {
    unsigned int index;
    float weight;
};

enum LanczosSlot : unsigned int {
    kLanczosFrame = 0,  // texture, horizontal pass only
    kLanczosTaps = 0,
    kLanczosIntermediate = 1,  // packed FP32 RGB
    kLanczosParams = 2,
    kLanczosOutput = 3,  // vertical pass only
};

struct LanczosParams {
    unsigned int frame_width, frame_height;
    unsigned int width, height;  // final stage's pixel grid
    unsigned int columns, rows;  // visible resized pixels, before padding
    unsigned int x_taps, y_taps;
    unsigned int reflect;
};

}  // namespace image
}  // namespace kernels
}  // namespace kinomtl
