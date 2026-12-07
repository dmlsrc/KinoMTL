// The sampler kernel family's shared header: the argument-table slots and parameter structs that
// sampler.metal and its host code both use. Every field is a 4-byte scalar, so the layouts agree in
// MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace sampler {

// Slots of noise_latent_*.
enum NoiseLatentSlot : unsigned int {
    kNoiseLatentInput = 0,   // F16 [tokens][channels]: the latent being noised
    kNoiseLatentNoise = 1,   // F16, the same shape
    kNoiseLatentClean = 2,   // F16, the same shape: the conditioning stream (masked only)
    kNoiseLatentMask = 3,    // F32 [tokens]: 1 noises a token, 0 keeps it clean (masked only)
    kNoiseLatentOutput = 4,  // F16 or F32, the same shape; may be the input
    kNoiseLatentParams = 5,
};

struct NoiseLatentParams {
    unsigned int count;     // elements, a multiple of 4
    unsigned int channels;  // per token, a multiple of 4
    float scale;            // the noise level the latent moves to
    unsigned int masked;    // 1: composite over the clean stream by each token's mask
};

// Slots of sampler_step_*.
enum StepSlot : unsigned int {
    kStepLatent = 0,    // F16 [tokens][channels]: the sample at sigma
    kStepVelocity = 1,  // F16, the same shape: the transformer's prediction
    kStepNoise = 2,     // F16, the same shape: the ancestral step's renoise (ancestral only)
    kStepClean = 3,     // F16, the same shape (masked only)
    kStepMask = 4,      // F32 [tokens] (masked only)
    kStepOutput = 5,    // F16 or F32, the same shape; may be the latent
    kStepParams = 6,
};

// What a step does after converting the prediction to x0.
enum StepKind : unsigned int {
    kStepToX0 = 0,       // the last step of either sampler: x0 itself
    kStepEuler = 1,      // deterministic Euler
    kStepAncestral = 2,  // rectified-flow Euler ancestral, renoised
};

struct StepParams {
    unsigned int count;     // elements, a multiple of 4
    unsigned int channels;  // per token, a multiple of 4
    unsigned int kind;      // StepKind
    unsigned int masked;    // 1: per-token timesteps and the clean stream's composite
    float sigma;            // the step's noise level, an unmasked token's timestep
    float euler_ratio;      // Euler: sigma_next / sigma
    float keep;             // ancestral: sigma_down / sigma, the sample's share
    float take;             // ancestral: 1 - keep, x0's share
    float scale;            // ancestral: alpha_next / (alpha_down + 1e-12)
    float renoise;          // ancestral: the noise's factor
};

}  // namespace sampler
}  // namespace kernels
}  // namespace kinomtl
