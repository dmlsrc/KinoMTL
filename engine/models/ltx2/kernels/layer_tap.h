// The layer tap's kernel family's shared header: the launch constants, argument-table slots and
// parameter struct that layer_tap.metal and its host code both use. Every field is a 4-byte
// scalar, so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace layer_tap {

// The threads of every threadgroup the family launches. An enumerator, because MSL keeps
// program-scope variables in the constant address space.
enum Launch : unsigned int {
    kThreads = 256,
};

// Slots of ltx_layer_tap_gather.
enum GatherSlot : unsigned int {
    kGatherSource = 0,       // F16 [rows][width]
    kGatherDestination = 1,  // F16 [count][width]
    kGatherRows = 2,         // U32 [count]: the source row of each destination row
    kGatherParams = 3,
};

// A thread per value of the destination, the grid's rows its rows.
struct GatherParams {
    unsigned int width;
    unsigned int count;
};

}  // namespace layer_tap
}  // namespace ltx2
}  // namespace kinomtl
