// The catalog of the models composition knows (model.hpp): the one file of the generic
// configuration that includes a model's, config/MODEL/.
#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <string>
#include <string_view>

#include "config/ltx2/model.hpp"
#include "config/model.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::config {

namespace {

// A model, built from its parts when the catalog first names it, once.
template <const ModelConfiguration& (*Parts)()>
const Model& built() {
    static const Model model(Parts());
    return model;
}

struct Entry {
    std::string_view name;
    const Model& (*model)();
};

// KinoMTL runs LTX-2 alone.
constexpr std::array kCatalog = {Entry{"ltx2", built<ltx2::configuration>}};

constexpr auto kNames = [] {
    std::array<std::string_view, std::size(kCatalog)> names{};
    for (std::size_t i = 0; i < names.size(); ++i) {
        names[i] = kCatalog[i].name;
    }
    return names;
}();

}  // namespace

std::string_view default_model() { return "ltx2"; }

std::span<const std::string_view> model_names() { return kNames; }

const Model& model_named(std::string_view name) {
    for (const Entry& entry : kCatalog) {
        if (entry.name == name) {
            const Model& model = entry.model();
            if (model.name() != name) {
                throw Error("the catalog's model " + std::string(name) + " reads the schema of " +
                            model.name());
            }
            return model;
        }
    }
    throw Error("KinoMTL has no model " + std::string(name));
}

}  // namespace kinomtl::config
