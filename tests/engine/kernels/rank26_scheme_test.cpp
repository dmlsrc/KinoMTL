// AlphaTensor's rank-26 scheme (rank26_scheme.h) in its three tensor-axis layouts: in the catalog's
// own, 012, and in 102 and 120, which the header derives from it, the 26 products' coefficients
// give the dense block product exactly in integers, all 1024 identities of each layout's grid.
#include "engine/kernels/rank26_scheme.h"

#include <span>
#include <string>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace scheme = kernels::rank26_scheme;

template <int Blocks>
using Rows = int[scheme::kRank][Blocks];

// The identities of a layout whose A is M x K blocks, B K x N and the output M x N, with tables
// U[p][i * K + j], V[p][i * N + j] and W[p][j * M + i]: the sum over the 26 products is 1 for each
// (A block, B block, output block) the dense block product joins and 0 for every other. Returns
// how many fail.
template <int M, int K, int N>
int failing(const Rows<M * K>& u, const Rows<K * N>& v, const Rows<M * N>& w) {
    int wrong = 0;
    for (int a = 0; a < M * K; ++a) {
        for (int b = 0; b < K * N; ++b) {
            for (int o = 0; o < M * N; ++o) {
                int total = 0;
                for (int p = 0; p < scheme::kRank; ++p) {
                    total += std::span(std::span(u)[p])[a] * std::span(std::span(v)[p])[b] *
                             std::span(std::span(w)[p])[o];
                }
                // A's block (a / K, a % K) times B's (b / N, b % N) lands in the output's block
                // (o % M, o / M) when the rows, the inner index and the columns all agree.
                const int expected = a / K == o % M && a % K == b / N && b % N == o / M ? 1 : 0;
                wrong += total != expected ? 1 : 0;
            }
        }
    }
    return wrong;
}

void check_layouts() {
    const int catalog = failing<2, 4, 4>(scheme::kU, scheme::kV, scheme::kW);
    KINOMTL_EXPECT(catalog == 0, "layout 012, the catalog's tables: " + std::to_string(catalog) +
                                     " of the 1024 identities fail");
    const int reversed = failing<scheme::kM102, scheme::kK102, scheme::kN102>(
        scheme::kU102.rows, scheme::kV102.rows, scheme::kW102.rows);
    KINOMTL_EXPECT(reversed == 0, "layout 102, the catalog's edges reversed: " +
                                      std::to_string(reversed) + " of the 1024 identities fail");
    const int roles =
        failing<scheme::kM120, scheme::kK120, scheme::kN120>(scheme::kV, scheme::kW, scheme::kU);
    KINOMTL_EXPECT(roles == 0, "layout 120, the catalog's tables in other roles: " +
                                   std::to_string(roles) + " of the 1024 identities fail");
}

}  // namespace

int main() {
    return test::run("rank26_scheme", [] { check_layouts(); });
}
