// The layer tap (layer_tap.hpp): chosen rows of an F16 matrix copied to consecutive rows.
#include <metal_stdlib>

#include "engine/models/ltx2/kernels/layer_tap.h"

using namespace metal;
using namespace kinomtl::ltx2::layer_tap;

// Destination row r is source row rows[r], value for value.
[[kernel]] void ltx_layer_tap_gather(const device half* source [[buffer(kGatherSource)]],
                                     device half* destination [[buffer(kGatherDestination)]],
                                     const device uint* rows [[buffer(kGatherRows)]],
                                     constant GatherParams& p [[buffer(kGatherParams)]],
                                     uint2 position [[thread_position_in_grid]]) {
    if (position.x >= p.width || position.y >= p.count) {
        return;
    }
    destination[(ulong)position.y * p.width + position.x] =
        source[(ulong)rows[position.y] * p.width + position.x];
}
