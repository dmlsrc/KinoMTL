#include "config/model.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>

#include "config/self_check.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::config {

Model::Model(const ModelConfiguration& parts) : parts_(parts), schema_(read_schema(parts.files())) {
    check_shared_rules();
    check_names(schema_, named_paths(schema_.model, parts_));
    check_generic_names(schema_);
    for (const GenerateField& field : schema_.fields) {
        // The irrelevant-reject policy refuses an option only when the restart gives it; no LTX-2
        // option has one, and KinoMTL's restart does not apply it.
        for (const StagePolicy& policy : field.restart) {
            if (policy.mode == StageMode::refused) {
                throw Error(field.path + ": a stage policy KinoMTL's restart does not apply");
            }
        }
        by_path_.emplace(field.path, &field);
        names_.push_back(field.path);
    }
    std::sort(names_.begin(), names_.end());
}

const GenerateField* Model::find_field(std::string_view name) const {
    const auto found = by_path_.find(name);
    return found == by_path_.end() ? nullptr : found->second;
}

const GenerateField& Model::field_of_type(FieldType type) const {
    const GenerateField* found = nullptr;
    for (const GenerateField& field : schema_.fields) {
        if (field.type == type) {
            if (found != nullptr) {
                throw Error(name() + " has two options of one type: " + found->path + " and " +
                            field.path);
            }
            found = &field;
        }
    }
    if (found == nullptr) {
        throw Error(name() + " has no option of the type its seed action needs");
    }
    return *found;
}

std::string Model::environment_prefix() const { return config::environment_prefix(name()); }

}  // namespace kinomtl::config
