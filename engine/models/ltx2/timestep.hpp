// LTX's timestep path: each timestep's sinusoid, and AdaLN's MLP from it to a stream's
// modulation rows and embedded timestep.
//
// A step runs the path once for each distinct timestep, not for each token. With a uniform
// denoise mask every token shares one; conditioning gives each distinct mask value a row of its
// own, which the modulation kernels select per token (kernels/modulation.hpp).
#pragma once

#include <functional>
#include <span>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// The sinusoid AdaLN reads for timestep t, sigma times the timestep multiplier: for i below
// half = out.size() / 2, out[i] = cos(t * f[i]) and out[half + i] = sin(t * f[i]), where
// f[i] = exp(-ln(10000) * i / half). The frequencies and the arguments t * f[i] are FP32, as
// LTX computes them, and each feature is rounded once to FP16.
void timestep_features(float t, std::span<_Float16> out);

class AdaLn {
   public:
    // Buffers for the path of `weights`, which must outlive this, over up to `max_rows`
    // timesteps.
    AdaLn(runtime::Gpu& gpu, const AdaLnWeights& weights, int max_rows);

    // Writes the sinusoids of `timesteps`, a row each, and encodes the path over them:
    //
    //   embedded    linear_2(silu(linear_1(sinusoid)))
    //   modulation  linear(silu(embedded))
    //
    // The sinusoids are written now, so the commands of an earlier encode must have completed.
    // Throws kinomtl::Error, before encoding anything, for no timesteps or more than max_rows.
    void encode(const kernels::ProductKernels& kernels, runtime::CommandBuffer& commands,
                std::span<const float> timesteps);
    // Jobs that build the four product pipelines encode() runs (layers::Linear::build_for), one
    // each, for runtime::run_concurrently ahead of the first encode, before or after its weights
    // bind: for weights of `features` timestep features, an `embedding` wide embedding and
    // `outputs` modulation values. They read `kernels`, which must outlive them.
    static std::vector<std::function<void()>> pipeline_builds(
        const kernels::ProductKernels& kernels, std::int64_t features, std::int64_t embedding,
        std::int64_t outputs);

    int rows() const noexcept { return rows_; }
    // FP16 [rows, embedding width].
    runtime::TensorView embedded() const [[clang::lifetimebound]];
    // FP16 [rows, count, width]: the rows ModulationTable adds to a block's table.
    runtime::TensorView modulation() const [[clang::lifetimebound]];

   private:
    const AdaLnWeights* weights_;
    int max_rows_;
    int rows_ = 0;
    runtime::Buffer sinusoid_;   // FP16 [max_rows, features], written by the CPU
    runtime::Buffer hidden_;     // FP16 [max_rows, width]: silu(linear_1)
    runtime::Buffer embedded_;   // FP16 [max_rows, width]
    runtime::Buffer activated_;  // FP16 [max_rows, width]: silu(linear_2)
    runtime::Buffer modulation_;
};

}  // namespace kinomtl::ltx2
