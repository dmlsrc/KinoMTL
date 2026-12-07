// The sparse attention kernel family's shared header: the argument-table slots, function
// constants, shapes and parameter block that sparse_attention.metal and its host code both use.
// Every field is a 4-byte scalar, so the layouts agree in MSL and C++.
//
// One call runs its kernels in turn on buffers it hands from one to the next, each in one slot
// whichever kernel reads or writes it. Routing order is the order a call gives its tokens: routing
// row t is input row order[t], and 64 routing rows make a block.
#pragma once

namespace kinomtl {
namespace kernels {
namespace sparse_attention {

// Argument-table slots.
enum Slot : unsigned int {
    kQueries = 0,         // FP16 [tokens, heads * 128], input order
    kKeys = 1,            // FP16 [tokens, heads * 128], input order
    kValues = 2,          // FP16 [tokens, heads * 128], input order
    kOrder = 3,           // U32 [tokens]: routing row t is input row order[t]
    kRoutedQueries = 4,   // FP16 [tokens, heads * 128], routing order
    kRoutedKeys = 5,      // FP16 [tokens, heads * 128], routing order
    kRoutedValues = 6,    // FP16 [tokens, heads * 128], routing order
    kQueryMeans = 7,      // F32 [heads, blocks, 128]
    kKeyMeans = 8,        // FP16 [heads, blocks, 128]
    kValueMeans = 9,      // FP16 [heads, blocks, 128]
    kKeyStatistics = 10,  // F32 [heads, 2, 128]: the key means' center over the blocks, then
                          // their variance about it
    kCounts = 11,         // U32 [heads, blocks]: each routing row's routed blocks
    kScores = 12,         // F32 [heads, blocks, blocks]: each routing row's score of each block
    kLists = 13,          // U16 [heads, blocks, blocks]: routed blocks ascending, then the rest
    kWords = 14,          // U32 [heads, blocks, words]: bit b % 32 of word b / 32 marks block b
    kOutput = 15,         // FP16 [tokens, heads * 128], input order
    kParams = 16,
    kKeyVariances = 17,     // FP16 [heads, blocks, 128]: each block's per-dimension key variance
    kFirstOrder = 18,       // F32 [heads, 128, 128]: each head's first-order matrix G
    kQueryFirstOrder = 19,  // F32 [tokens, heads * 128]: q G for each routing-order query
};

// Function constant indices.
enum FunctionConstant : unsigned int {
    kHeadsConstant = 0,       // uint: heads, so the row stride heads * 128 is a constant
    kScoresConstant = 1,      // uint: 1 for the threshold to write its scores for the selection
    kTokensConstant = 2,      // uint: the attention's token count, compiled in
    kVarianceConstant = 3,    // uint: 1 for the preparation to take each block's key variance
    kFirstOrderConstant = 4,  // uint: 1 for the attention to add the first-order term
};

enum Shape : unsigned int {
    kBlock = 64,               // routing rows a block holds
    kHeadDim = 128,            // the one head width
    kWordBits = 32,            // blocks a routing word marks
    kMaxBlocks = 4096,         // the most blocks a call routes: 262,144 tokens
    kMaxWords = 128,           // kMaxBlocks / kWordBits
    kMaxGridBits = 16,         // the most bits of a Morton grid's side: sides below 65,536
    kOrderThreads = 256,       // a Morton order threadgroup, one token a thread
    kPrepareColumns = 8,       // columns a preparation thread reads
    kPrepareThreads = 256,     // the most threads in a preparation threadgroup
    kStatisticsThreads = 128,  // one per dimension
    kThresholdRows = 8,        // routing rows a threshold threadgroup scores
    kScoreBlocks = 4,          // query blocks an error-score threadgroup scores
    kScoreThreads = 128,       // four SIMD groups, one a query block
    kMatrixSlab = 32,          // key dimensions (rows) of G a first-order matrix threadgroup forms
    kMatrixThreads = 128,      // four SIMD groups
    kProductQueries = 128,     // queries a first-order product threadgroup multiplies
    kProductThreads = 256,     // eight SIMD groups
    kRoutingThreads = 256,     // a threshold or selection threadgroup
    kQueryTile = 32,           // queries an attention threadgroup computes
    kAttentionThreads = 128,   // four SIMD groups
};

// The routing order of a frames x height x width raster grid with tokens - frames * height * width
// tokens after it: the grid along a 3-D Morton curve, then the tokens after it in their own order.
struct OrderParams {
    unsigned int frames;
    unsigned int height;
    unsigned int width;
    unsigned int tokens;
    unsigned int bits;  // bits of the largest side: each side's coordinate has `bits` code bits
};

struct Params {
    unsigned int tokens;
    unsigned int blocks;       // (tokens + 63) / 64
    unsigned int words;        // (blocks + 31) / 32
    unsigned int last_length;  // tokens in the last block
    float tau;                 // the routing threshold's standard deviations above the mean
    float log2_scale;          // 1 / sqrt(128) times log2(e): a score's log2 weight per dot unit
    float log2_scale_squared;  // its square, rounded once
    float variance_epsilon;    // added to a row's score variance before the square root
    float inverse_blocks;      // 1 / blocks, for the means over the blocks
    float full_bias;           // ln(64) sqrt(128): a whole block's log length in dot units
    float last_bias;           // the same of the last block's length
    float full_weight;         // 1 / 64: a whole block's mean-key weight per token
    float last_weight;         // 1 / last_length
};

}  // namespace sparse_attention
}  // namespace kernels
}  // namespace kinomtl
