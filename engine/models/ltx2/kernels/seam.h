// The chunk-seam kernel family's shared header: the launch constants, argument-table slots and
// parameter struct that seam.metal and its host code both use. Every field is a 4-byte scalar, so
// the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace seam {

// The threads of every threadgroup the family launches. An enumerator, because MSL keeps
// program-scope variables in the constant address space.
enum Launch : unsigned int {
    kThreads = 256,
};

// Slots of ltx_seam_crossfade.
enum CrossfadeSlot : unsigned int {
    kCrossfadeHeld = 0,      // F16 [frames][values]: the earlier chunk's frames, blended in place
    kCrossfadeIncoming = 1,  // F16 [frames][values]: the later chunk's same frames
    kCrossfadeParams = 2,
};

// A thread per four values of a frame, the grid's rows the frames: frame f of the dispatch is
// frame first + f of a blend of count frames.
struct CrossfadeParams {
    unsigned int quads;  // four-value groups in a frame
    unsigned int first;
    unsigned int count;
};

// Slots of ltx_seam_keep_exposure.
enum KeepExposureSlot : unsigned int {
    kKeepLatent = 0,       // F16 [tokens][channels]: one latent frame's rows, shifted in place
    kKeepHeldOutput = 1,   // F32 [channels]: the previous chunk's output over the carried frames
    kKeepHeldStart = 2,    // F32 [channels]: this chunk's start over the same frames
    kKeepFrameStart = 3,   // F32 [channels]: the frame's start
    kKeepFrameOutput = 4,  // F32 [channels]: the frame's output, before the shift
    kKeepParams = 5,
};

// A thread per four values of the rows: quads of them in all, channel_quads in a token. Each mean
// is a channel's, over the rows its slot names.
struct KeepExposureParams {
    unsigned int quads;
    unsigned int channel_quads;
};

}  // namespace seam
}  // namespace ltx2
}  // namespace kinomtl
