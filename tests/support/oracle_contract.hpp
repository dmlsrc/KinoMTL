// The contract a port's output is held to against a reference computed in double precision:
// every value finite, its largest difference and its RMS difference each within a bound of the
// reference's scale, and its cosine with the reference within half the bound's square of 1.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <print>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"

namespace kinomtl::test {

// What the contract measures of a candidate against its reference.
struct ContractMeasures {
    bool finite = true;
    double max_ratio = 0.0;  // the largest difference over the reference's scale
    double rms_ratio = 0.0;  // the RMS difference over the reference's RMS
    double cosine = 0.0;
};

inline ContractMeasures contract_measures(std::span<const double> candidate,
                                          std::span<const double> reference) {
    ContractMeasures m;
    double largest = 0.0, largest_difference = 0.0;
    double reference_squares = 0.0, difference_squares = 0.0, candidate_squares = 0.0, dot = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        m.finite = m.finite && std::isfinite(candidate[i]);
        const double d = candidate[i] - reference[i];
        largest = std::max(largest, std::fabs(reference[i]));
        largest_difference = std::max(largest_difference, std::fabs(d));
        reference_squares += reference[i] * reference[i];
        difference_squares += d * d;
        dot += candidate[i] * reference[i];
        candidate_squares += candidate[i] * candidate[i];
    }
    const auto count = static_cast<double>(reference.size());
    const double reference_rms = std::sqrt(reference_squares / count);
    const double scale = std::max({largest, reference_rms, 1e-12});
    m.max_ratio = largest_difference / scale;
    m.rms_ratio = std::sqrt(difference_squares / count) / std::max(reference_rms, scale * 0x1p-12);
    m.cosine = dot / std::sqrt(candidate_squares * reference_squares);
    return m;
}

// Prints `name`'s measures and expects them within `bound`, 1/256 unless given, failing at the
// calling line; returns them.
inline ContractMeasures expect_contract(
    std::span<const double> candidate, std::span<const double> reference, std::string_view name,
    double bound = 0x1p-8, std::source_location where = std::source_location::current()) {
    const ContractMeasures m = contract_measures(candidate, reference);
    const std::string label(name);
    std::print("{}: max {:.2e}, rms {:.2e} of the reference, cosine 1 - {:.2e}\n", label.c_str(),
               m.max_ratio, m.rms_ratio, 1.0 - m.cosine);
    const auto line = static_cast<int>(where.line());
    expect(m.finite, label + ": a value is not finite", where.file_name(), line);
    expect(m.max_ratio <= bound && m.rms_ratio <= bound && m.cosine >= 1.0 - 0.5 * bound * bound,
           label + ": max " + std::to_string(m.max_ratio) + ", rms " + std::to_string(m.rms_ratio) +
               ", cosine " + std::to_string(m.cosine),
           where.file_name(), line);
    return m;
}

// A view's elements as doubles.
inline std::vector<double> read_doubles(const runtime::TensorView& view) {
    const std::vector<float> values = runtime::read_floats(view);
    return {values.begin(), values.end()};
}

}  // namespace kinomtl::test
