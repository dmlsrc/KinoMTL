// The layer tap's kernel (layer_tap.metal) on the host: rows of an F16 matrix gathered into
// consecutive rows, for the diagnostic that records a denoise step's projection inputs
// (models/ltx2/layer_tap.hpp).
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"

namespace kinomtl::ltx2 {

// The family's pipeline, built when it is made.
class LayerTapKernels {
   public:
    explicit LayerTapKernels(runtime::Gpu& gpu);
    runtime::Pipeline gather;
};

// Copies `count` rows of the F16 matrix at `source`, `width` values each, to consecutive rows at
// `destination`: destination row r is source row rows[r], `rows` a U32 [count] buffer's address.
// Puts barriers before and after its dispatch. Throws kinomtl::Error, before encoding anything,
// for a null address or a width or count of zero or past 32 bits.
void encode_gather(const LayerTapKernels& kernels, runtime::CommandBuffer& commands,
                   std::uint64_t source, std::uint64_t destination, std::uint64_t rows,
                   std::int64_t width, std::int64_t count);

}  // namespace kinomtl::ltx2
