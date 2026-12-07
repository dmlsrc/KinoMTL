// The checks every part makes (error.hpp, Require): a failed one stops the run with an Error whose
// message names the part that checked before what failed, a part without a name gives the message
// alone, and a check that holds throws nothing.
#include "kinomtl/error.hpp"

#include <string>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

// What `check` throws for `condition`: its message, or "none".
std::string thrown(const Require& check, bool condition, const std::string& message) {
    return test::thrown([&] { check(condition, message); });
}

void check_require() {
    constexpr Require named("rms_norm: ");
    constexpr Require unnamed;
    KINOMTL_EXPECT(thrown(named, false, "the width must be a multiple of 4") ==
                       "rms_norm: the width must be a multiple of 4",
                   "a failed check names its part first");
    KINOMTL_EXPECT(thrown(unnamed, false, "w must be [4, 8]") == "w must be [4, 8]",
                   "a part without a name gives the message alone");
    KINOMTL_EXPECT(thrown(named, true, "unused") == "none", "a check that holds throws nothing");
}

}  // namespace

int main() {
    return test::run("error", [] { check_require(); });
}
