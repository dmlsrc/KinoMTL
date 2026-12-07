// The model catalog (catalog.hpp): LTX-2, named ltx2, with two generations, whose names LTX's own
// model files test holds to its model files'; and no family under any other name, flux2 among
// them.
#include "kinomtl/catalog.hpp"

#include <string_view>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

void check_catalog() {
    KINOMTL_EXPECT(models().size() == 1, "one family");
    const ModelEntry* entry = find_model("ltx2");
    KINOMTL_EXPECT(entry != nullptr && entry == &models()[0] && entry->display_name == "LTX-2",
                   "ltx2 is LTX-2, listed first");
    KINOMTL_EXPECT(entry != nullptr && entry->generations.size() == 2, "LTX-2 has two generations");
    for (const std::string_view other : {"flux2", "LTX2", "ltx", ""}) {
        KINOMTL_EXPECT(find_model(other) == nullptr, "no family is named that");
    }
}

}  // namespace

int main() {
    return test::run("catalog", [] { check_catalog(); });
}
