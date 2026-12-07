// The latent AdaIN kernel family's shared header: the launch constants, argument-table slots and
// parameter structs that adain.metal and its host code both use. Every field is a 4-byte scalar,
// so the layouts agree in MSL and C++.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace adain {

// The threads of every threadgroup the family launches, and the tokens each thread of the
// statistics passes sums in order before the threadgroup's sums pair up; and the region window's
// largest radius, 7 tokens, a window of 15. Enumerators, because MSL keeps program-scope variables
// in the constant address space.
enum Launch : unsigned int {
    kThreads = 256,
    kTokensPerThread = 32,
    kMaxRegionRadius = 7,
};

// Slots of ltx_adain_partials and ltx_adain_partials_f32, which read F16 and F32 values.
enum PartialsSlot : unsigned int {
    kPartialsInput = 0,       // F16 or F32 [tokens][channels]
    kPartialsStatistics = 1,  // F32 [2][channels]: pass 1 reads the means, row 1
    kPartialsOutput = 2,      // F32 [chunks][channels]
    kPartialsParams = 3,
};

// One threadgroup per chunk of lanes x kTokensPerThread tokens: thread t holds channels
// 4 (t % vectors) to 4 (t % vectors) + 3 of tokens t / vectors, t / vectors + lanes, ... of the
// chunk, vectors x lanes = kThreads. Pass 0 sums the values, pass 1 their squared distances from
// the channel's mean.
struct PartialsParams {
    unsigned int tokens;
    unsigned int vectors;  // channels / 4, a power of two up to kThreads
    unsigned int lanes;    // kThreads / vectors
    unsigned int pass;
};

// Slots of ltx_adain_finalize.
enum FinalizeSlot : unsigned int {
    kFinalizePartials = 0,    // F32 [chunks][channels]
    kFinalizeStatistics = 1,  // F32 [2][channels]: each channel's std, then its mean
    kFinalizeParams = 2,
};

// One threadgroup per four channels: each thread sums the chunks it strides over, then the
// threadgroup's sums pair up. Pass 0 writes the mean, sum / tokens; pass 1 the unbiased standard
// deviation, sqrt(sum / (tokens - 1)).
struct FinalizeParams {
    unsigned int chunks;
    unsigned int channels;
    float tokens;  // exact: the host keeps it at most 2^24
    unsigned int pass;
};

// Slots of ltx_adain_region_levels.
enum RegionSlot : unsigned int {
    kRegionLatent = 0,     // F16 [frames][height][width][channels]: the upscaled latent
    kRegionReference = 1,  // F16 [frames][height / 2][width / 2][channels]: the stage-1 latent
    kRegionOutput = 2,     // F32 [frames][height][width][channels]
    kRegionParams = 3,
};

// One thread per four channels of a token of the latent's grid: the mean of the reference's
// values over the token's window, each reference token copied 2 x 2 onto the latent's grid, less
// the mean of the latent's own over the same window. The window is (2 radius + 1) tokens square
// within the token's frame, its coordinates held to the frame's edges.
struct RegionParams {
    unsigned int quads;    // frames x height x width x vectors, the half4 values
    unsigned int vectors;  // channels / 4, a power of two
    unsigned int height;   // the latent's frame, both even
    unsigned int width;
    unsigned int radius;  // at most kMaxRegionRadius
};

// Slots of ltx_adain_restyle.
enum RestyleSlot : unsigned int {
    kRestyleLatent = 0,     // F16 [tokens][channels], read and written in place
    kRestyleReference = 1,  // F32 [2][channels]: the reference's std, then its mean
    kRestyleOwn = 2,        // F32 [2][channels]: the latent's own
    kRestyleParams = 3,
    kRestyleRegion = 4,      // F32 [tokens][channels]: the region levels, read when region > 0
    kRestyleRegionMean = 5,  // F32 [2][channels]: their means in row 1, read when region > 0
};

// `factor` is the lerp's when `split` is 0, the spread then following it; with `split` 1 it is
// the level's alone and `spread` the spread's. `region` adds the region levels less their means,
// times it; at 0 the kernel reads neither region slot.
struct RestyleParams {
    unsigned int quads;    // tokens x channels / 4, the half4 values
    unsigned int vectors;  // channels / 4, a power of two
    float factor;
    float spread;
    unsigned int split;
    float region;
};

// The anchored push's kernels (adain.hpp): the texture estimate of each stage-1 token, its
// bilinear upsampling to the upscaled latent's grid, each token's spatial support there, its
// persistence over the neighboring latent frames and its factor, and the restyle at each token's
// factor. The texture estimate reads 128 channels, one SIMD group of 32 lanes per token and four
// channels per lane, and the windows are odd squares of at most kMaxTextureRadius tokens each side.
enum TextureLaunch : unsigned int {
    kTextureChannels = 128,
    kTextureLanes = 32,
    kMaxTextureRadius = 3,
};

// Slots of ltx_adain_texture_energy.
enum EnergySlot : unsigned int {
    kEnergyLatent = 0,        // F16 [frames][height][width][128]: the stage-1 latent
    kEnergyCoefficients = 1,  // F32 [3][128]: the features' coefficients
    kEnergyOutput = 2,        // F32 [frames][height][width]
    kEnergyParams = 3,
};

// One SIMD group per token of the stage-1 latent's grid, kThreads / kTextureLanes tokens per
// threadgroup: each lane takes four channels' three features, x, square_scale min(x^2,
// square_cap) and |x - its radius box mean|, against their coefficients; the lanes' sums add up,
// and the energy is exp(clamp(sum + bias, logit_low, logit_high)) - floor, clamped to [0, 1].
struct EnergyParams {
    unsigned int tokens;  // frames x height x width
    unsigned int height;  // the stage-1 latent's frame
    unsigned int width;
    unsigned int radius;  // the box window's, at most kMaxTextureRadius
    float bias;
    float square_scale;
    float square_cap;
    float logit_low;
    float logit_high;
    float floor;
};

// Slots of ltx_adain_texture_upsample.
enum UpsampleSlot : unsigned int {
    kUpsampleEnergy = 0,  // F32 [frames][height / 2][width / 2]
    kUpsampleOutput = 1,  // F32 [frames][height][width]
    kUpsampleParams = 2,
};

// One thread per token of the upscaled grid: the energy upsampled 2x each side bilinearly, with
// half-pixel centers and the edges held, each output a quarter of the way from its own source
// value toward its neighbor's on the side it lies, along each row, then between the rows.
struct UpsampleParams {
    unsigned int tokens;  // frames x height x width, the upscaled grid's
    unsigned int height;  // the upscaled latent's frame, both even
    unsigned int width;
};

// Slots of ltx_adain_texture_support.
enum SupportSlot : unsigned int {
    kSupportEnergy = 0,  // F32 [frames][height][width]: the upsampled energy
    kSupportOutput = 1,  // F32 [frames][height][width]
    kSupportParams = 2,
};

// One thread per token of the upscaled grid: q, the ramp (smoothstep) of luma_scale x energy from
// ramp_low to ramp_high, times the ramp of q's radius box mean, the edges held, from support_low
// to support_high.
struct SupportParams {
    unsigned int tokens;
    unsigned int height;
    unsigned int width;
    unsigned int radius;  // the support window's, at most kMaxTextureRadius
    float luma_scale;
    float ramp_low;
    float ramp_high;
    float support_low;
    float support_high;
};

// Slots of ltx_adain_texture_map.
enum MapSlot : unsigned int {
    kMapSupport = 0,  // F32 [support frames][height][width]
    kMapOutput = 1,   // F32 [frames][height][width][4]: gate, gate > 0, factor, gate >= 1
    kMapParams = 2,
};

// One thread per token of the map: the gate, its support at most the largest support within the
// radius square around it, held to the frame, in each neighboring frame of the support that
// exists; and its factor, fma(gate, rise, background). The support may hold frames beside the
// map's, which the persistence reads for a chunk of a longer clip: the map's frame f is the
// support's frame f + first.
struct MapParams {
    unsigned int tokens;  // the map's
    unsigned int frames;  // the support's
    unsigned int first;   // the map's first frame in the support
    unsigned int height;
    unsigned int width;
    unsigned int radius;  // the persistence window's, at most kMaxTextureRadius
    float background;
    float rise;  // the texture's factor less the background's, at least 0
};

// Slots of ltx_adain_restyle_map: ltx_adain_restyle's, the latent read alone, with the factor map
// in slot 6 and the restyled latent's destination, which may be the latent, in slot 7.
enum MapRestyleSlot : unsigned int {
    kMapRestyleFactors = 6,  // F32 [tokens][4]: the factor in column 2
    kMapRestyleOutput = 7,   // F16 [tokens][channels]
};

}  // namespace adain
}  // namespace ltx2
}  // namespace kinomtl
