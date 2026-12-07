// The Gemma kernel family's shared header: the argument-table slots, function constants, launch
// limits and parameter blocks that gemma.metal and its host code both use. Every field is a 4-byte
// scalar, so the layouts agree.
#pragma once

namespace kinomtl {
namespace ltx2 {
namespace gemma {

// Argument-table slots.
enum Slot : unsigned int {
    kInput = 0,     // rows to normalize, F32 or F16
    kOutput = 1,    // the result rows
    kWeight = 2,    // F32 norm weight [features]
    kResidual = 3,  // the residual rows a normalized row adds to, F32 or F16
    kParams = 4,
    kInverse = 5,  // F32 inverse RMS of each state row
    kVideo = 6,    // FP16 video features
    kAudio = 7,    // FP16 audio features
    kQueries = 8,  // FP16 [tokens, heads * head_dim]
    kKeys = 9,     // FP16 [tokens, kv_heads * head_dim]
    kValues = 10,  // FP16 [tokens, kv_heads * head_dim]
};

// Function constant indices.
enum FunctionConstant : unsigned int {
    kFeatureDimConstant = 0,  // uint: a row's features
    kVectorsConstant = 1,     // uint: 4-element vectors each thread holds of its row
    kHeadDimConstant = 2,     // uint: an attention head's width, 256 or 512
    kHeadsConstant = 3,       // uint: query heads
    kKvHeadsConstant = 4,     // uint: key and value heads, dividing the query heads
};

enum Launch : int {
    kMaxVectors = 8,  // per thread, so a row of up to kMaxVectors * 4 * 256 features
    kMaxThreadgroupSize = 256,
    kQueryRows = 8,   // an attention threadgroup's queries
    kKeyTile = 32,    // the keys an attention threadgroup takes at a time
    kSimdGroups = 4,  // an attention threadgroup's SIMD groups, each a quarter of the head
};

// A norm: out = x / sqrt(mean(x^2) + eps) * w, or with a residual,
// out = (residual + x / sqrt(mean(x^2) + eps) * w) * scale.
struct NormParams {
    unsigned int rows;
    float eps;
    float scale;
};

// The projection's features of the states [layers, tokens, width]: for token t, feature h and
// layer l, video[t][h * layers + l] = states[l][t][h] * inverse[l][t] * video_scale, and the
// audio's with audio_scale.
struct FeatureParams {
    unsigned int tokens;
    unsigned int layers;
    unsigned int width;
    float video_scale;
    float audio_scale;
};

// Causal attention: query i attends to keys j with j <= i and i - j < window.
struct AttentionParams {
    unsigned int tokens;
    unsigned int window;
    float scale;
};

}  // namespace gemma
}  // namespace ltx2
}  // namespace kinomtl
