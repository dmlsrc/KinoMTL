#include "engine/kernels/sampler.hpp"

#include <cmath>
#include <string>

#include "engine/kernels/counts.hpp"
#include "engine/kernels/sampler.h"
#include "kinomtl/error.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"

namespace kinomtl::kernels {

namespace {

using runtime::DType;
using runtime::TensorView;

constexpr std::uint32_t kThreadgroup = 256;

constexpr Require require("sampler: ");

// A dense F16 [tokens, channels] latent, channels a multiple of 4.
void require_latent(const TensorView& view, const std::string& what) {
    require(view.dtype == DType::f16 && view.rank == 2 && view.is_dense() && view.dim(1) % 4 == 0 &&
                view.dim(0) > 0,
            what + " must be dense F16 [tokens, channels], channels a multiple of 4, not " +
                view.describe());
    // The kernel's element indices are 32-bit, including a last threadgroup's idle threads.
    require(view.numel() < (std::int64_t{1} << 31),
            what + " has more elements than the kernel's 32-bit indexing reaches");
    require(view.address % 8 == 0, what + " needs 8-byte alignment");
}

void require_like(const TensorView& view, const TensorView& latent, DType dtype,
                  const std::string& what) {
    require(view.dtype == dtype && view.is_dense() && view.same_shape(latent),
            what + " must be dense " + std::string(runtime::dtype_name(dtype)) + " " +
                runtime::shape_text(latent) + ", not " + view.describe());
    require(view.address % (4 * runtime::dtype_size(dtype)) == 0,
            what + " needs alignment for a four-value vector");
}

const runtime::Pipeline& output_pipeline(const TensorView& output, const TensorView& latent,
                                         const runtime::Pipeline& f16,
                                         const runtime::Pipeline& f32) {
    require((output.dtype == DType::f16 || output.dtype == DType::f32) && output.is_dense() &&
                output.same_shape(latent),
            "the output must be dense F16 or F32 " + runtime::shape_text(latent) + ", not " +
                output.describe());
    require(output.address % (4 * runtime::dtype_size(output.dtype)) == 0,
            "the output needs alignment for a four-value vector");
    return output.dtype == DType::f16 ? f16 : f32;
}

void bind_conditioned(runtime::CommandBuffer& commands, const Conditioned* conditioned,
                      const TensorView& latent, std::uint32_t mask_slot, std::uint32_t clean_slot) {
    if (conditioned == nullptr) {
        // Both slots remain declared arguments. The unmasked branch never reads them.
        commands.bind(mask_slot, latent.address);
        commands.bind(clean_slot, latent.address);
        return;
    }
    require(
        conditioned->mask.dtype == DType::f32 && conditioned->mask.is_dense() &&
            conditioned->mask.numel() == latent.dim(0),
        "the mask must be dense F32 with one value per token, not " + conditioned->mask.describe());
    require(conditioned->mask.address % alignof(float) == 0, "the mask needs F32 alignment");
    require_like(conditioned->clean, latent, DType::f16, "the clean latent");
    commands.bind(mask_slot, conditioned->mask.address);
    commands.bind(clean_slot, conditioned->clean.address);
}

runtime::Size3 groups_for(std::int64_t count) { return {groups(count / 4, kThreadgroup), 1, 1}; }

}  // namespace

// A step's scalars, each operation rounded to FP32, in the order written. The Euler ratio, an FP32
// quotient, equals the quotient in double narrowed to FP32 exactly. The 1e-12 terms and the floor
// at 0 change nothing for sigmas up to 1, but are part of the formula.
StepCoefficients StepCoefficients::of(Sampler sampler, float sigma, float sigma_next) {
    require(std::isfinite(sigma) && sigma > 0.0f,
            "a step's sigma must be positive and finite, not " + text::shortest(sigma));
    require(std::isfinite(sigma_next) && sigma_next >= 0.0f && sigma_next < sigma,
            "a step's next sigma must be finite, at least 0 and below its sigma, not " +
                text::shortest(sigma_next));
    StepCoefficients step;
    step.sigma = sigma;
    if (sigma_next == 0.0f) {
        step.kind = sampler::kStepToX0;
        return step;
    }
    if (sampler == Sampler::euler) {
        step.kind = sampler::kStepEuler;
        step.euler_ratio = sigma_next / sigma;
        return step;
    }
    // eta = 1 and s_noise = 1; both multiply exactly.
    step.kind = sampler::kStepAncestral;
    const float ratio = sigma_next / sigma;
    const float downstep_ratio = 1.0f + (ratio - 1.0f) * 1.0f;
    const float sigma_down = sigma_next * downstep_ratio;
    const float alpha_next = 1.0f - sigma_next;
    const float alpha_down = 1.0f - sigma_down;
    step.keep = sigma_down / sigma;
    step.take = 1.0f - step.keep;
    const float next_squared = sigma_next * sigma_next;
    const float down_squared = sigma_down * sigma_down;
    const float alpha_next_squared = alpha_next * alpha_next;
    const float alpha_down_squared = alpha_down * alpha_down;
    const float product = down_squared * alpha_next_squared;
    const float renoise_squared = next_squared - product / (alpha_down_squared + 1e-12f);
    step.renoise = std::sqrt(std::fmax(renoise_squared, 0.0f));
    step.scale = alpha_next / (alpha_down + 1e-12f);
    return step;
}

bool StepCoefficients::renoises() const noexcept { return kind == sampler::kStepAncestral; }

SamplerKernels::SamplerKernels(runtime::Gpu& gpu) {
    const runtime::Library& library = gpu.library("sampler");
    noise_f16_ = library.pipeline("noise_latent_f16");
    noise_f32_ = library.pipeline("noise_latent_f32");
    step_f16_ = library.pipeline("sampler_step_f16");
    step_f32_ = library.pipeline("sampler_step_f32");
}

void SamplerKernels::encode_noise(runtime::CommandBuffer& commands, const TensorView& latent,
                                  const TensorView& noise, float scale, const TensorView& output,
                                  const Conditioned* conditioned) const {
    require_latent(latent, "the latent");
    require_like(noise, latent, DType::f16, "the noise");
    const runtime::Pipeline& pipeline = output_pipeline(output, latent, noise_f16_, noise_f32_);
    require(std::isfinite(scale), "the noise level must be finite");
    commands.bind(sampler::kNoiseLatentInput, latent.address);
    commands.bind(sampler::kNoiseLatentNoise, noise.address);
    bind_conditioned(commands, conditioned, latent, sampler::kNoiseLatentMask,
                     sampler::kNoiseLatentClean);
    commands.bind(sampler::kNoiseLatentOutput, output.address);
    const sampler::NoiseLatentParams params{static_cast<std::uint32_t>(latent.numel()),
                                            static_cast<std::uint32_t>(latent.dim(1)), scale,
                                            conditioned != nullptr ? 1u : 0u};
    commands.bind_constant(sampler::kNoiseLatentParams, params);
    commands.barrier();
    commands.dispatch(pipeline, groups_for(latent.numel()), {kThreadgroup, 1, 1});
}

void SamplerKernels::encode_step(runtime::CommandBuffer& commands, const TensorView& latent,
                                 const TensorView& velocity, const TensorView* noise,
                                 const StepCoefficients& step, const TensorView& output,
                                 const Conditioned* conditioned) const {
    require_latent(latent, "the latent");
    require_like(velocity, latent, DType::f16, "the velocity");
    const runtime::Pipeline& pipeline = output_pipeline(output, latent, step_f16_, step_f32_);
    require(step.kind <= sampler::kStepAncestral, "unknown step kind");
    require(step.renoises() == (noise != nullptr),
            step.renoises() ? "an ancestral step that renoises needs noise"
                            : "only an ancestral step that renoises takes noise");
    commands.bind(sampler::kStepLatent, latent.address);
    commands.bind(sampler::kStepVelocity, velocity.address);
    if (noise != nullptr) {
        require_like(*noise, latent, DType::f16, "the noise");
    }
    // Non-ancestral branches never read noise, but its declared slot must still be bound.
    commands.bind(sampler::kStepNoise, noise != nullptr ? noise->address : latent.address);
    bind_conditioned(commands, conditioned, latent, sampler::kStepMask, sampler::kStepClean);
    commands.bind(sampler::kStepOutput, output.address);
    const sampler::StepParams params{static_cast<std::uint32_t>(latent.numel()),
                                     static_cast<std::uint32_t>(latent.dim(1)),
                                     step.kind,
                                     conditioned != nullptr ? 1u : 0u,
                                     step.sigma,
                                     step.euler_ratio,
                                     step.keep,
                                     step.take,
                                     step.scale,
                                     step.renoise};
    commands.bind_constant(sampler::kStepParams, params);
    commands.barrier();
    commands.dispatch(pipeline, groups_for(latent.numel()), {kThreadgroup, 1, 1});
}

}  // namespace kinomtl::kernels
