// The self-check (self_check.hpp): the option names the code uses, listed at build time by who runs
// the code, each list sorted and each name once: the generic code names only options every model
// shares; the shared rules name exactly the names they declare, which hold the models that list
// them; LTX-2's own code names its rules', its binding's and its restart's options. Every name the
// code LTX-2 runs uses is one of its options, and a name it does not declare is refused by name.
#include "config/self_check.hpp"

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/layer_rules.hpp"
#include "config/model.hpp"
#include "config/schema_reader.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

// What check_names refuses `paths` with, or "none" when it takes them.
std::string refusal(const config::ModelSchema& schema, std::vector<std::string_view> paths) {
    return test::thrown([&] { config::check_names(schema, paths); });
}

bool sorted_once(std::span<const std::string_view> names) {
    return std::is_sorted(names.begin(), names.end()) &&
           std::adjacent_find(names.begin(), names.end()) == names.end();
}

void check_listed() {
    const config::Model& model = config::model_named("ltx2");
    const std::span<const std::string_view> generic = config::generic_named_paths();
    KINOMTL_EXPECT(
        sorted_once(generic) && !generic.empty() &&
            std::all_of(generic.begin(), generic.end(),
                        [&](std::string_view name) { return model.find_field(name)->shared; }),
        "the generic code names options every model shares, and no model's own");
    const std::span<const std::string_view> shared = config::shared_rule_named_paths();
    std::vector<std::string_view> declared = config::shared_rules_paths();
    std::sort(declared.begin(), declared.end());
    KINOMTL_EXPECT(sorted_once(shared) &&
                       std::equal(shared.begin(), shared.end(), declared.begin(), declared.end()),
                   "the shared rules name exactly the paths they declare");
    const std::span<const std::string_view> own = config::model_named_paths("ltx2");
    const auto listed = [&](std::string_view path) {
        return std::binary_search(own.begin(), own.end(), path);
    };
    KINOMTL_EXPECT(sorted_once(own), "LTX-2's names sorted, each once");
    KINOMTL_EXPECT(listed("frames") && listed("vae_tiling") && listed("stage2_sparse_attention") &&
                       listed("weights_path") && listed("restart_from") && listed("dry_run") &&
                       listed("hf_home"),
                   "the names LTX-2's layer rules, record rules, binding, restart and dry run use");
    KINOMTL_EXPECT(!listed("prompt_file"), "a shared rule's name is not LTX-2's own");
    KINOMTL_EXPECT(config::model_named_paths("nonesuch").empty(),
                   "a model without a directory of its own names none");
}

void check_schema() {
    const config::Model& model = config::model_named("ltx2");
    const config::ModelSchema& schema = model.schema();
    const std::vector<std::string_view> names = config::named_paths("ltx2", model.parts());
    KINOMTL_EXPECT(refusal(schema, names) == "none", "every name the code LTX-2 runs is LTX-2's");
    KINOMTL_EXPECT(std::binary_search(names.begin(), names.end(), "prompt_file") &&
                       std::binary_search(names.begin(), names.end(), "output_prefix") &&
                       std::binary_search(names.begin(), names.end(), "restart"),
                   "the shared rules LTX-2 lists hold it to their names, beside its own");
    KINOMTL_EXPECT(refusal(schema, {"vae_tiling", "frames"}) == "none", "two options");
    const std::string m = refusal(schema, {"frames", "nonesuch", "gone"});
    KINOMTL_EXPECT(m == "KinoMTL's code names nonesuch, gone, which ltx2 does not declare",
                   "the names it lacks, named: " + m);
}

}  // namespace

int main() {
    return test::run("self_check", [] {
        check_listed();
        check_schema();
    });
}
