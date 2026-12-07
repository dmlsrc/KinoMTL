// The GroupNorm kernel family's shared header: the argument-table slots and parameter structs that
// group_norm.metal and its host code both use. Every field is a 4-byte scalar, so the layouts agree
// in MSL and C++.
#pragma once

namespace kinomtl {
namespace kernels {
namespace group_norm {

// Slots of group_norm_partials.
enum PartialsSlot : unsigned int {
    kPartialsInput = 0,       // F16 [pixels][channels]
    kPartialsStatistics = 1,  // F32 [2][groups]: each group's mean, then its 1 / sqrt(var + eps)
    kPartialsOutput = 2,      // F32 [chunks][groups]
    kPartialsParams = 3,
};

// One threadgroup per chunk of `chunk_pixels` pixels, one thread per four channels. Pass 0 sums
// each group's values over the chunk; pass 1 sums their squared distances from the group's mean,
// which pass 0's finalize wrote.
struct PartialsParams {
    unsigned int pixels;
    unsigned int channels;
    unsigned int groups;
    unsigned int chunk_pixels;
    unsigned int pass;
};

// Slots of group_norm_finalize.
enum FinalizeSlot : unsigned int {
    kFinalizePartials = 0,    // F32 [chunks][groups]
    kFinalizeStatistics = 1,  // F32 [2][groups]
    kFinalizeParams = 2,
};

// One thread per group sums the chunks' partials in chunk order: pass 0 writes the mean, pass 1
// the reciprocal root of the variance plus eps.
struct FinalizeParams {
    unsigned int chunks;
    unsigned int groups;
    float count;  // values per group: pixels times the group's channels
    float eps;
    unsigned int pass;
};

// Slots of group_norm_apply.
enum ApplySlot : unsigned int {
    kApplyInput = 0,       // F16 [pixels][channels]
    kApplyStatistics = 1,  // F32 [2][groups]
    kApplyGamma = 2,       // F32 [channels]
    kApplyBeta = 3,        // F32 [channels]
    kApplyResidual = 4,    // F16, the input's layout (with a residual only)
    kApplyOutput = 5,      // F16, the input's layout; may be the input or the residual
    kApplyParams = 6,
};

struct ApplyParams {
    unsigned int pixels;
    unsigned int channels;  // a multiple of 4
    unsigned int group_channels;
    unsigned int residual;  // 1: add the residual after the affine
    unsigned int silu;      // 1: SiLU last
};

}  // namespace group_norm
}  // namespace kernels
}  // namespace kinomtl
