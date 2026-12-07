// The HDR kernel family's shared header: argument-table slots and parameters that hdr.metal and
// its host code both use. Every field is a 4-byte scalar, so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace hdr {

// The model's working signal, which the decoder's codes carry.
enum Working : unsigned int {
    kWorkingAcescct = 0,  // ACEScct of ACEScg light
    kWorkingLogc3 = 1,    // LogC3 (EI 800) of Rec.709 light
};

// A row-major 3x3 matrix of linear light, from the working primaries to an output's.
struct Matrix {
    float m00, m01, m02;
    float m10, m11, m12;
    float m20, m21, m22;
};

// What kinomtl_hdr_exr writes.
enum ExrEncoding : unsigned int {
    kExrLinear = 0,   // the working light through the matrix
    kExrAcescct = 1,  // the ACEScct codes of that light
    kExrCodes = 2,    // the working codes themselves
};

// Slots of kinomtl_hdr_exr.
enum ExrSlot : unsigned int {
    kExrFrame = 0,   // F16 [H][W][3]: the decoder's output, in [-1, 1]
    kExrOutput = 1,  // F16 [H][3][W]: each row's B, G and R values in turn, as an EXR stores them
    kExrParams = 2,
};

struct ExrParams {
    unsigned int width;     // W
    unsigned int height;    // H
    unsigned int working;   // Working
    unsigned int encoding;  // ExrEncoding
    Matrix matrix;
};

// Slots of kinomtl_hdr_pq.
enum PqSlot : unsigned int {
    kPqFrame = 0,   // F16 [H][W][3]
    kPqOutput = 1,  // U16 [H][W][3]: PQ codes times 65535, rounded
    kPqParams = 2,
};

struct PqParams {
    unsigned int pixels;  // H x W
    unsigned int working;
    Matrix matrix;  // to BT.2020 display light over 10000 cd/m2
};

// Slots of kinomtl_hdr_hlg.
enum HlgSlot : unsigned int {
    kHlgFrame = 0,  // F16 [H][W][3]
    kHlgParams = 1,
};

// Its texture slots: the planes of a 10-bit 4:2:0 frame.
enum HlgTexture : unsigned int {
    kHlgLuma = 0,    // R16Uint, W x H
    kHlgChroma = 1,  // RG16Uint, W / 2 x H / 2: Cb, then Cr
};

struct HlgParams {
    unsigned int width;   // W, even
    unsigned int height;  // H, even
    unsigned int working;
    Matrix matrix;  // to BT.2020 linear light, 1.0 still at 203 cd/m2
};

}  // namespace hdr
}  // namespace kernels
}  // namespace kinomtl
