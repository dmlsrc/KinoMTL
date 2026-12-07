// Flow matching's sampling arithmetic around a denoiser: noising a latent toward fresh noise, and a
// denoising step's update from the denoiser's velocity prediction (the rectified-flow Euler
// ancestral step follows Diffusers' LTX-2 scheduler; see THIRD_PARTY_LICENSES.md). Each
// value is computed in FP32 and rounded once on store; x0 and a step's result stay FP32 on the way.
// Every product rounds in a statement of its own, so no multiply and add fuse.
//
// One thread per four elements of a token-major latent [tokens][channels], whose channels are a
// multiple of 4.
#include <metal_stdlib>

#include "engine/kernels/sampler.h"

using namespace metal;
using namespace kinomtl::kernels::sampler;

inline float4 load4(const device half* values, uint first) {
    return float4(*reinterpret_cast<const device half4*>(values + first));
}

inline void store4(device half* values, uint first, float4 value) {
    *reinterpret_cast<device half4*>(values + first) = half4(value);
}

inline void store4(device float* values, uint first, float4 value) {
    *reinterpret_cast<device float4*>(values + first) = value;
}

// value m + clean (1 - m): a token's masked composite over the clean stream.
inline float4 composite(float4 value, float4 clean, float m) {
    const float4 kept = value * m;
    const float rest = 1.0f - m;
    const float4 restored = clean * rest;
    return kept + restored;
}

// The Gaussian noiser: the latent moved toward the noise by `scale`, then, masked, composited
// over the clean stream: clean + m (latent + scale (noise - latent) - clean).
template <typename TO>
[[kernel]] void noise_latent(const device half* latent [[buffer(kNoiseLatentInput)]],
                             const device half* noise [[buffer(kNoiseLatentNoise)]],
                             const device half* clean [[buffer(kNoiseLatentClean)]],
                             const device float* mask [[buffer(kNoiseLatentMask)]],
                             device TO* output [[buffer(kNoiseLatentOutput)]],
                             constant NoiseLatentParams& p [[buffer(kNoiseLatentParams)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint first = gid * 4u;
    if (first >= p.count) {
        return;
    }
    const float4 base = load4(latent, first);
    const float4 toward = load4(noise, first) - base;
    const float4 moved = p.scale * toward;
    float4 noised = base + moved;
    if (p.masked != 0u) {
        const float m = mask[first / p.channels];
        const float4 c = load4(clean, first);
        const float4 delta = noised - c;
        const float4 kept = m * delta;
        noised = c + kept;
    }
    store4(output, first, noised);
}

template [[host_name("noise_latent_f16")]] [[kernel]]
decltype(noise_latent<half>) noise_latent<half>;
template [[host_name("noise_latent_f32")]] [[kernel]]
decltype(noise_latent<float>) noise_latent<float>;

// One denoising step after the transformer: x0 = x - t v, with t the token's timestep (sigma, or
// m sigma masked), composited over the clean stream when masked; then x0 itself, Euler's
// x0 + (sigma_next / sigma)(x - x0), or the ancestral keep x + take x0, scaled and renoised, and
// then composited again so conditioned tokens stay clean.
template <typename TO>
[[kernel]] void sampler_step(const device half* latent [[buffer(kStepLatent)]],
                             const device half* velocity [[buffer(kStepVelocity)]],
                             const device half* noise [[buffer(kStepNoise)]],
                             const device half* clean [[buffer(kStepClean)]],
                             const device float* mask [[buffer(kStepMask)]],
                             device TO* output [[buffer(kStepOutput)]],
                             constant StepParams& p [[buffer(kStepParams)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint first = gid * 4u;
    if (first >= p.count) {
        return;
    }
    const bool masked = p.masked != 0u;
    const float m = masked ? mask[first / p.channels] : 1.0f;
    const float4 c = masked ? load4(clean, first) : float4(0.0f);
    const float timestep = masked ? m * p.sigma : p.sigma;
    const float4 x = load4(latent, first);
    const float4 tv = timestep * load4(velocity, first);
    float4 x0 = x - tv;
    if (masked) {
        x0 = composite(x0, c, m);
    }
    float4 result = x0;
    if (p.kind == kStepEuler) {
        const float4 delta = x - x0;
        const float4 step = p.euler_ratio * delta;
        result = x0 + step;
    } else if (p.kind == kStepAncestral) {
        const float4 kept = p.keep * x;
        const float4 taken = p.take * x0;
        const float4 deterministic = kept + taken;
        const float4 scaled = p.scale * deterministic;
        const float4 renoise = load4(noise, first) * p.renoise;
        result = scaled + renoise;
        if (masked) {
            result = composite(result, c, m);
        }
    }
    store4(output, first, result);
}

template [[host_name("sampler_step_f16")]] [[kernel]]
decltype(sampler_step<half>) sampler_step<half>;
template [[host_name("sampler_step_f32")]] [[kernel]]
decltype(sampler_step<float>) sampler_step<float>;
