// The dense attention kernel family's shared header: the argument-table slots, function
// constants, launch shape and parameter block that attention.metal and its host code both use.
// Every field is a 4-byte scalar, so the layouts agree.
#pragma once

namespace kinomtl {
namespace kernels {
namespace attention {

// Argument-table slots.
enum Slot : unsigned int {
    kQueries = 0,  // FP16 [query tokens, heads * head_dim]
    kKeys = 1,     // FP16 [key tokens, heads * head_dim]
    kValues = 2,   // FP16 [key tokens, heads * head_dim]
    kOutput = 3,   // FP16 [query tokens, heads * head_dim]
    kParams = 4,
    kKeyWeights = 5,  // F32 [key tokens], weights or pre-scaled biases in the pipelines taking them
};

// Function constant indices.
enum FunctionConstant : unsigned int {
    kHeadsConstant = 0,    // uint: heads, so the row stride heads * head_dim is a constant
    kKeyTailConstant = 1,  // uint: 1 if the key count is not a multiple of the key tile
    kKeyBiasConstant = 2,  // uint: the KeyBiasMode
};

// What kKeyBiasConstant adds to the unscaled scores q.k before the softmax.
enum KeyBiasMode : unsigned int {
    kNoKeyBias = 0,
    kRectangleBias = 1,   // Params' score bias, on its rectangle of scores
    kKeyWeightsBias = 2,  // each key's weight from kKeyWeights times Params' score bias, on every
                          // query's score with the keys of Params' key range
};

enum Launch : int {
    kSimdGroups = 4,
    kThreads = 128,  // per threadgroup: four SIMD groups
    kKeyTile = 16,   // keys staged per tile
};

struct Params {
    unsigned int query_tokens;
    unsigned int key_tokens;
    // The key bias, read only by the pipelines built with a KeyBiasMode other than kNoKeyBias.
    // With kRectangleBias, `score_bias` is added to the unscaled scores q.k of the queries in
    // [bias_query_first, bias_query_end) with the keys in [bias_key_first, bias_key_end). It is
    // the logit bias times sqrt(head_dim), which the kernel's scale of the scores turns back into
    // the logit bias. With kKeyWeightsBias, the query range is unused: every query's score with a
    // key k in [bias_key_first, bias_key_end) gains the weight of k times `score_bias`, which is
    // then sqrt(head_dim), so that the weight is a logit bias. Its key range is nonempty or
    // [0, 0), which no key tile meets, so that the kernel can clamp its reads into the range.
    // The query-key biases specialization takes pre-scaled biases in kKeyWeights and uses both
    // ranges. It does not read score_bias.
    unsigned int bias_query_first;
    unsigned int bias_query_end;
    unsigned int bias_key_first;
    unsigned int bias_key_end;
    float score_bias;
};

enum ExpandKeyBiasSlot : unsigned int {
    kExpandKeyBiasOutput = 0,
    kExpandKeyBiasRanges = 1,
    kExpandKeyBiasParams = 2,
};

struct ScaledKeyBiasRange {
    unsigned int first;
    unsigned int end;
    float score_bias;
};

struct ExpandKeyBiasParams {
    unsigned int keys;
    unsigned int ranges;
};

}  // namespace attention
}  // namespace kernels
}  // namespace kinomtl
