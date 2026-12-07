#include "engine/models/ltx2/kernels/layer_tap.hpp"

#include <limits>

#include "engine/models/ltx2/kernels/layer_tap.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("LTX layer tap kernel: ");

}  // namespace

LayerTapKernels::LayerTapKernels(runtime::Gpu& gpu) {
    const runtime::PipelineRequest requests[] = {
        {&gather, "ltx_layer_tap_gather", {}, layer_tap::kThreads},
    };
    gpu.library("ltx2_layer_tap").build(requests);
}

void encode_gather(const LayerTapKernels& kernels, runtime::CommandBuffer& commands,
                   std::uint64_t source, std::uint64_t destination, std::uint64_t rows,
                   std::int64_t width, std::int64_t count) {
    require(source != 0 && destination != 0 && rows != 0, "a gather needs three GPU addresses");
    constexpr std::int64_t kMax = std::numeric_limits<std::uint32_t>::max();
    require(width > 0 && width <= kMax && count > 0 && count <= kMax,
            "a gather's width and count must be positive 32-bit counts");
    commands.barrier();
    commands.bind(layer_tap::kGatherSource, source);
    commands.bind(layer_tap::kGatherDestination, destination);
    commands.bind(layer_tap::kGatherRows, rows);
    commands.bind_constant(layer_tap::kGatherParams,
                           layer_tap::GatherParams{static_cast<std::uint32_t>(width),
                                                   static_cast<std::uint32_t>(count)});
    commands.dispatch(
        kernels.gather,
        {static_cast<std::uint32_t>((width + layer_tap::kThreads - 1) / layer_tap::kThreads),
         static_cast<std::uint32_t>(count), 1},
        {layer_tap::kThreads, 1, 1});
    commands.barrier();
}

}  // namespace kinomtl::ltx2
