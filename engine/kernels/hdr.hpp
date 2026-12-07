// The HDR kernel family (hdr.metal) on the host: an HDR run's decoded frames into what its outputs
// store: an EXR frame's half-float pixels, BT.2100 PQ codes for HEIC frames, and BT.2100 HLG
// Y'CbCr in an x420 pixel buffer for the MP4.
#pragma once

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::kernels {

// The model's working signal, which its decoded codes clip((x + 1) / 2, 0, 1) carry.
enum class HdrWorking {
    acescct,  // ACEScct of linear ACEScg light: LTX-2.5's
    logc3,    // ARRI LogC3 at EI 800 of linear Rec.709 light: LTX-2.3's SDR-to-HDR adapter's
};

// What an HDR run's EXR frames hold, as --hdr names it.
enum class HdrAuthoring {
    srgb_linear,  // SRGB_LINEAR: linear Rec.709 light
    acescg,       // ACESCG: linear ACEScg light
    acescct,      // ACESCCT: ACEScct codes of linear ACEScg light
};

// BT.2408's HDR reference white: the display light, in cd/m2, that working light 1.0 stands for in
// the PQ and HLG outputs; hlg_x420.h carries it for HLG as its own constant, 203 / 1000.
inline constexpr double kHdrReferenceWhite = 203.0;

// Every pipeline of the family, built once before any timed work.
class HdrKernels {
   public:
    explicit HdrKernels(runtime::Gpu& gpu);

    runtime::Pipeline exr;
    runtime::Pipeline pq;
    runtime::Pipeline hlg;
};

// One decoded frame, dense F16 [H, W, 3] in the decoder's [-1, 1], into an EXR frame's pixels,
// dense F16 [H, 3, W] at an FP16 address, each row's B, G and R values in turn as an OpenEXR file
// stores them uncompressed, the values as `authoring` holds them. Linear authoring
// takes the working light through primaries_matrix (primaries.hpp), negative values kept; ACEScct
// authoring writes the working codes themselves when they are ACEScct, and otherwise the ACEScct
// codes of the light in ACEScg primaries. Throws kinomtl::Error for views of another type or
// shape.
void encode_hdr_exr(const HdrKernels& kernels, runtime::CommandBuffer& commands,
                    const runtime::TensorView& frame, HdrWorking working, HdrAuthoring authoring,
                    const runtime::TensorView& output);

// One decoded frame into BT.2100 PQ codes, dense U16 [H, W, 3] at a 2-byte address, each
// round(65535 PQ): the working light, negative values clipped, into BT.2020 light, clipped again,
// read as display light with 1.0 at kHdrReferenceWhite. Throws kinomtl::Error for views of another
// type or shape.
void encode_hdr_pq(const HdrKernels& kernels, runtime::CommandBuffer& commands,
                   const runtime::TensorView& frame, HdrWorking working,
                   const runtime::TensorView& output);

// One decoded frame into BT.2100 HLG, BT.2020 Y'CbCr in the planes of an x420 pixel buffer:
// `luma` (r16_uint, W x H) and `chroma` (rg16_uint, W / 2 x H / 2). The working light into BT.2020
// as for PQ, then the HLG reference display's inverse OOTF, its nominal peak 1000 cd/m2, and the
// OETF, packed and sited as hlg_x420.h does it. W and H must be even. Throws kinomtl::Error for
// views of another type or shape.
void encode_hdr_hlg(const HdrKernels& kernels, runtime::CommandBuffer& commands,
                    const runtime::TensorView& frame, HdrWorking working,
                    const runtime::Texture& luma, const runtime::Texture& chroma);

}  // namespace kinomtl::kernels
