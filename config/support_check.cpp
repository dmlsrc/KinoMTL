#include "config/support_check.hpp"

#include <map>
#include <utility>

#include "config/admission.hpp"
#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/value_paths.hpp"

namespace kinomtl::config {

// KinoMTL's own refusals, once composition's rules have passed both layers: a fixed field whose
// effective value is not KinoMTL's, named in the highest layer that gives it, so a lower layer's
// value that a higher one replaces is not refused. A source-only field, which its layer rule
// consumes, as its model says the effective values keep it.
void check_support(const GenerateConfiguration& c) {
    const std::string file = c.config_file.string();
    // The highest layer that gives `path`, and, for the environment, the variable that gave
    // `named`, which the refusal names as the environment's own messages do.
    const auto admission = [&](std::string_view path, std::string_view named) {
        if (value_at(c.command_line, path) != nullptr) {
            return Admission{kCommandLine};
        }
        if (value_at(c.file, path) != nullptr) {
            return Admission{file};
        }
        if (value_at(c.saved, path) != nullptr) {
            return Admission{"saved configuration"};
        }
        const auto variable = c.environment_variables.find(named);
        return Admission{variable == c.environment_variables.end() ? std::string_view("environment")
                                                                   : variable->second};
    };
    const Model& model = *c.model;
    for (const GenerateField& field : model.fields()) {
        if (field.support != FieldSupport::one_value) {
            continue;
        }
        if (field.source_only) {
            const auto consumed = model.parts().consumed_source != nullptr
                                      ? model.parts().consumed_source(c.effective, field.path)
                                      : std::nullopt;
            if (consumed) {
                check_fixed(admission(consumed->first, field.path), field, consumed->second,
                            field.path);
            }
        } else if (const text::Value* value = given(c.effective, field.path)) {
            check_fixed(admission(field.path, field.path), field, *value, field.path);
        }
    }
}

}  // namespace kinomtl::config
