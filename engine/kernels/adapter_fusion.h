// Shared layout for bounded low-rank products and their destination check.
#pragma once

namespace kinomtl {
namespace kernels {
namespace adapter_fusion {

// kBaseScale: an F8 base's scale, one float.
enum Slot : unsigned int {
    kTerms = 0,
    kBase = 1,
    kOutput = 2,
    kFailure = 3,
    kParams = 4,
    kBaseScale = 5,
};
enum Constant : unsigned int {
    kBaseType = 0,
    kOutputType = 1,
    kTransposed = 2,
    kTermCount = 3,
    kCheck = 4,
    kRows = 5,
    kColumns = 6,
    kDownTypes = 7,
    kUpTypes = 8,
    kRank0 = 9,
    kRank1 = 10,
    kRank2 = 11,
    kRank3 = 12,
    kRank4 = 13,
    kRank5 = 14,
    kRank6 = 15,
    kRank7 = 16,
    kMainTerm = 17,
    kMainCopies = 18,
    kDestinationLayout = 19,
    kDestinationBlocks = 20,
};

struct Term {
    unsigned long down;
    unsigned long up;
    unsigned int rank;
    unsigned int down_type;
    unsigned int up_type;
    float scale;
};

struct Params {
    unsigned int rows;
    unsigned int columns;
};

enum Bound : unsigned int { kMaximumTerms = 8, kMaximumRank = 512 };

}  // namespace adapter_fusion
}  // namespace kernels
}  // namespace kinomtl
