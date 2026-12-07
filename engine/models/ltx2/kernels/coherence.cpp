#include "engine/models/ltx2/kernels/coherence.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/models/ltx2/kernels/coherence.h"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::u32;
using runtime::CommandBuffer;
using runtime::DType;
using runtime::TensorView;

constexpr Require require("temporal coherence kernels: ");

// The most latent frames a grid takes: a bound on the kernels' loops, far past any clip.
constexpr std::int64_t kMaxFrames = 65536;

std::string grid_text(const CoherenceGrid& grid) {
    return std::to_string(grid.frames) + " frames x " + std::to_string(grid.positions) +
           " positions";
}

// Refuses a grid or window the kernels cannot take.
void require_grid(const CoherenceGrid& grid, std::int64_t window) {
    require(grid.frames >= 2 && grid.frames <= kMaxFrames && grid.positions > 0,
            "the grid needs 2 to " + std::to_string(kMaxFrames) +
                " frames, which attend to each other, and a position, not " + grid_text(grid));
    require(window == 0 || (window >= 3 && window % 2 == 1),
            "the window is an odd number of frames from 3, or 0 for the whole clip, not " +
                std::to_string(window));
}

// The heads of `rows`, dense F16 [tokens, heads x 128], 8-byte aligned, that hold the grid.
std::int64_t heads_of(const TensorView& rows, const CoherenceGrid& grid, const char* what) {
    require(rows.dtype == DType::f16 && rows.rank == 2 && rows.is_dense() && rows.dim(1) > 0 &&
                rows.dim(1) % coherence::kHeadDim == 0 && rows.address != 0 &&
                rows.address % 8 == 0,
            std::string("the ") + what + " must be dense F16 [tokens, heads x " +
                std::to_string(coherence::kHeadDim) + "], 8-byte aligned, not " + rows.describe());
    require(grid.frames * grid.positions <= rows.dim(0),
            std::string("the ") + what + "' " + std::to_string(rows.dim(0)) +
                " tokens do not hold a grid of " + grid_text(grid));
    return rows.dim(1) / coherence::kHeadDim;
}

bool is_f32(const TensorView& view, std::int64_t rows, std::int64_t columns) {
    return view.dtype == DType::f32 && view.rank == 2 && view.is_dense() && view.dim(0) == rows &&
           view.dim(1) == columns && view.address != 0 && view.address % 4 == 0;
}

}  // namespace

CoherenceKernels::CoherenceKernels(runtime::Gpu& gpu) {
    const runtime::PipelineRequest requests[] = {
        {&partials, "ltx_coherence_partials", {}, coherence::kThreads},
        {&finalize, "ltx_coherence_finalize", {}, coherence::kFinalizeThreads},
    };
    gpu.library("ltx2_coherence").build(requests);
}

std::int64_t coherence_window_frames(std::int64_t window, std::int64_t frames) noexcept {
    return window == 0 ? frames : std::min(window, frames);
}

void encode_coherence_partials(const CoherenceKernels& kernels, CommandBuffer& commands,
                               const TensorView& queries, const TensorView& keys,
                               const CoherenceGrid& grid, std::int64_t window,
                               const TensorView& partials) {
    require_grid(grid, window);
    const std::int64_t heads = heads_of(queries, grid, "queries");
    require(
        keys.same_shape(queries) && heads_of(keys, grid, "keys") == heads,
        "the keys must be the queries' shape, " + queries.describe() + ", not " + keys.describe());
    require(is_f32(partials, grid.positions, heads),
            "the partials must be dense F32 [" + std::to_string(grid.positions) + ", " +
                std::to_string(heads) + "], 4-byte aligned, not " + partials.describe());
    (void)u32(grid.positions * heads, "positions x heads");
    // n, the frames each query frame measures over: the window's, or the clip's for 0 or a window
    // longer than the clip.
    const std::int64_t span = coherence_window_frames(window, grid.frames);
    commands.bind(coherence::kPartialsQueries, queries.address);
    commands.bind(coherence::kPartialsKeys, keys.address);
    commands.bind(coherence::kPartialsOutput, partials.address);
    commands.bind_constant(
        coherence::kPartialsParams,
        coherence::PartialsParams{
            u32(grid.frames, "frames"), u32(grid.positions, "positions"), u32(heads, "heads"),
            u32(queries.dim(1), "row"), u32(span, "window frames"),
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(coherence::kHeadDim)))});
    commands.barrier();
    commands.dispatch(kernels.partials, {u32(heads, "heads"), u32(grid.positions, "positions"), 1},
                      {coherence::kThreads, 1, 1});
}

void encode_coherence_finalize(const CoherenceKernels& kernels, CommandBuffer& commands,
                               const TensorView& partials, const CoherenceGrid& grid,
                               std::int64_t window, double tau, const TensorView& gate,
                               const TensorView& scaled, const TensorView& record) {
    require_grid(grid, window);
    require(partials.dtype == DType::f32 && partials.rank == 2 && partials.is_dense() &&
                partials.dim(0) == grid.positions && partials.dim(1) > 0 && partials.address != 0,
            "the partials must be dense F32 [" + std::to_string(grid.positions) + ", heads], not " +
                partials.describe());
    require(std::isfinite(tau) && tau > 0.0,
            "tau must be finite and above 0, not " + std::to_string(tau));
    require(gate.dtype == DType::f32 && gate.rank == 2 && gate.dim(0) >= 1 && gate.dim(1) > 0 &&
                gate.strides[1] == 1 && gate.strides[0] >= gate.dim(1) && gate.address != 0 &&
                gate.address % 4 == 0,
            "the gate rows must be F32 [timesteps, width], each row's values dense and the rows "
            "at least a row apart, not " +
                gate.describe());
    require(is_f32(scaled, gate.dim(0), gate.dim(1)),
            "the scaled gate rows must be dense F32 [" + std::to_string(gate.dim(0)) + ", " +
                std::to_string(gate.dim(1)) + "], not " + scaled.describe());
    require(record.dtype == DType::f32 && record.rank == 1 && record.dim(0) == 2 &&
                record.is_dense() && record.address != 0 && record.address % 4 == 0,
            "the record must be dense F32 [2], not " + record.describe());
    const std::int64_t count = partials.numel();
    const std::int64_t span = coherence_window_frames(window, grid.frames);
    // The kernel's 32-bit offsets: every scaled value, and the last gate row's end.
    (void)u32(gate.dim(0) * gate.dim(1), "gate values");
    (void)u32((gate.dim(0) - 1) * gate.strides[0] + gate.dim(1), "gate span");
    commands.bind(coherence::kFinalizePartials, partials.address);
    commands.bind(coherence::kFinalizeGate, gate.address);
    commands.bind(coherence::kFinalizeScaled, scaled.address);
    commands.bind(coherence::kFinalizeRecord, record.address);
    commands.bind_constant(
        coherence::kFinalizeParams,
        coherence::FinalizeParams{
            u32(count, "positions x heads"), u32(gate.dim(0), "timesteps"),
            u32(gate.dim(1), "width"), u32(gate.strides[0], "gate stride"),
            static_cast<float>(static_cast<double>(count) * static_cast<double>(grid.frames)),
            static_cast<float>(tau) + static_cast<float>(span)});
    commands.barrier();
    commands.dispatch(kernels.finalize, {1, 1, 1}, {coherence::kFinalizeThreads, 1, 1});
}

}  // namespace kinomtl::ltx2
