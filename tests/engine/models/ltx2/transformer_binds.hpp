// A run's binds of its transformer, by stage: the load phases its events report, and the binds
// transformer_binds counts for its request, which the run's plan shows.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

#include "kinomtl/ltx2/events.hpp"
#include "kinomtl/ltx2/generate.hpp"

namespace kinomtl::test {

// Stage 1's and stage 2's binds.
using StageBinds = std::array<std::int64_t, 2>;

// An events callback that counts the load phases (Phase::load_transformer) a run starts, by stage,
// into `loads`.
inline std::function<void(const ltx2::GenerateEvent&)> count_loads(StageBinds& loads) {
    return [&loads](const ltx2::GenerateEvent& event) {
        if (event.kind == ltx2::GenerateEvent::Kind::started &&
            event.phase == ltx2::Phase::load_transformer) {
            ++loads.at(static_cast<std::size_t>(event.stage - 1));
        }
    };
}

// The binds transformer_binds counts for a run of `request`, 0 in a stage it does not denoise;
// with `retried`, stage 2's with those of the AdaIN guard's retry.
inline StageBinds counted_binds(const ltx2::GenerateRequest& request, bool retried = false) {
    const ltx2::TransformerBinds binds = ltx2::transformer_binds(request);
    return {binds.stage1.value_or(0), binds.stage2.value_or(0) + (retried ? binds.retry : 0)};
}

}  // namespace kinomtl::test
