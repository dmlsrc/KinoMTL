// Flow matching's sampling arithmetic around a denoiser (sampler.metal): noising a latent, and a
// denoising step's update from the denoiser's velocity prediction. Latents are token-major FP16
// [tokens, channels]; the arithmetic is FP32 with one rounding on store.
//
// A conditioned stream (image conditioning) carries a per-token mask, 1 where a token is generated
// and 0 where it holds a clean condition, and the clean latent beside it. Without one, every token
// is generated, which needs neither.
#pragma once

#include <cstdint>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::kernels {

// A conditioned stream's mask, F32 [tokens], and its clean latent, F16 [tokens, channels].
struct Conditioned {
    runtime::TensorView mask;
    runtime::TensorView clean;
};

// One step's scalars, from its two noise levels, computed in FP32. A step to sigma_next 0 is the
// last, x0 itself, for both samplers.
struct StepCoefficients {
    std::uint32_t kind = 0;  // sampler::StepKind
    float sigma = 0.0f;
    float euler_ratio = 0.0f;
    float keep = 0.0f;
    float take = 0.0f;
    float scale = 0.0f;
    float renoise = 0.0f;

    // Throws kinomtl::Error unless sigma is positive and finite and sigma_next is finite, at
    // least 0 and below sigma.
    static StepCoefficients of(Sampler sampler, float sigma, float sigma_next);
    // Whether the step adds noise, and so needs a draw: an ancestral step that is not the last.
    bool renoises() const noexcept;
};

class SamplerKernels {
   public:
    explicit SamplerKernels(runtime::Gpu& gpu);

    // The noiser: output = latent + scale (noise - latent), and with `conditioned` that
    // composited over the clean latent by each token's mask. `output` is F16, or F32 for
    // validation, of the latent's shape, and may be the latent itself. Throws kinomtl::Error,
    // before encoding anything, for views of other shapes or types.
    void encode_noise(runtime::CommandBuffer& commands, const runtime::TensorView& latent,
                      const runtime::TensorView& noise, float scale,
                      const runtime::TensorView& output,
                      const Conditioned* conditioned = nullptr) const;

    // One denoising step from the sample `latent` at the step's sigma and the denoiser's
    // `velocity`: x0 = latent - sigma velocity (each token's timestep is mask * sigma when
    // conditioned, and x0 is then composited over the clean latent), then the update the
    // coefficients select; an ancestral step that renoises takes `noise`, of the latent's shape,
    // and composites its result again. `output` as for encode_noise().
    void encode_step(runtime::CommandBuffer& commands, const runtime::TensorView& latent,
                     const runtime::TensorView& velocity, const runtime::TensorView* noise,
                     const StepCoefficients& step, const runtime::TensorView& output,
                     const Conditioned* conditioned = nullptr) const;

   private:
    runtime::Pipeline noise_f16_, noise_f32_;
    runtime::Pipeline step_f16_, step_f32_;
};

}  // namespace kinomtl::kernels
