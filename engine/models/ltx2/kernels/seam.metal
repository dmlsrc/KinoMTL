// Where a chunked run's chunks meet (seam.hpp): the earlier chunk's last decoded frames blended
// into the later chunk's decode of the same frames, frame by frame; and a later chunk's refined
// latent frame shifted, channel by channel, to the exposure its stage-2 start gives it. FP32
// arithmetic, one rounding to F16, safe math.
#include <metal_stdlib>

#include "engine/models/ltx2/kernels/seam.h"

using namespace metal;
using namespace kinomtl::ltx2::seam;

// Frame f of the dispatch, frame first + f of the blend, becomes held + w (incoming - held) with
// w = (first + f + 1) / (count + 1).
[[kernel]] void ltx_seam_crossfade(device half* held [[buffer(kCrossfadeHeld)]],
                                   const device half* incoming [[buffer(kCrossfadeIncoming)]],
                                   constant CrossfadeParams& p [[buffer(kCrossfadeParams)]],
                                   uint2 position [[thread_position_in_grid]]) {
    if (position.x >= p.quads) {
        return;
    }
    const ulong at = (ulong)position.y * p.quads + position.x;
    const float weight = float(p.first + position.y + 1u) / float(p.count + 1u);
    device half4* out = reinterpret_cast<device half4*>(held) + at;
    const float4 a = float4(*out);
    const float4 b = float4(reinterpret_cast<const device half4*>(incoming)[at]);
    *out = half4(fma(b - a, float4(weight), a));
}

// Each value of the frame's rows becomes x + (held_output - held_start) + (frame_start -
// frame_output), its channel's means: the frame's mean moved by the start's own change plus what
// the refine moved the carried frames by.
[[kernel]] void ltx_seam_keep_exposure(device half* latent [[buffer(kKeepLatent)]],
                                       const device float* held_output [[buffer(kKeepHeldOutput)]],
                                       const device float* held_start [[buffer(kKeepHeldStart)]],
                                       const device float* frame_start [[buffer(kKeepFrameStart)]],
                                       const device float* frame_output
                                       [[buffer(kKeepFrameOutput)]],
                                       constant KeepExposureParams& p [[buffer(kKeepParams)]],
                                       uint position [[thread_position_in_grid]]) {
    if (position >= p.quads) {
        return;
    }
    const uint quad = position % p.channel_quads;
    const float4 carried = reinterpret_cast<const device float4*>(held_output)[quad] -
                           reinterpret_cast<const device float4*>(held_start)[quad];
    const float4 frame = reinterpret_cast<const device float4*>(frame_start)[quad] -
                         reinterpret_cast<const device float4*>(frame_output)[quad];
    device half4* out = reinterpret_cast<device half4*>(latent) + position;
    *out = half4(float4(*out) + (carried + frame));
}
