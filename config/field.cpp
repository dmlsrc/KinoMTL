#include "config/field.hpp"

namespace kinomtl::config {

std::string_view name_of(FieldType type) {
    using T = FieldType;
    switch (type) {
        case T::boolean:
            return "boolean";
        case T::integer:
            return "integer";
        case T::number:
            return "number";
        case T::text:
            return "text";
        case T::path:
            return "path";
        case T::choice:
            return "choice";
        case T::text_choice:
            return "text_choice";
        case T::integers:
            return "integers";
        case T::numbers:
            return "numbers";
        case T::texts:
            return "texts";
        case T::seed:
            return "seed";
        case T::seeds:
            return "seeds";
        case T::onset_trim:
            return "onset_trim";
        case T::images:
            return "images";
        case T::adapters:
            return "adapters";
        case T::choice_or_number:
            return "choice_or_number";
        case T::choice_or_integer:
            return "choice_or_integer";
    }
    return {};
}

std::string_view name_of(FieldSupport support) {
    switch (support) {
        case FieldSupport::runs:
            return "runs";
        case FieldSupport::one_value:
            return "one value";
        case FieldSupport::planned:
            return "planned";
    }
    return {};
}

std::string_view name_of(FieldAction action) {
    switch (action) {
        case FieldAction::store:
            return "store";
        case FieldAction::boolean:
            return "boolean";
        case FieldAction::seed:
            return "seed";
        case FieldAction::record:
            return "record";
        case FieldAction::append:
            return "append";
    }
    return {};
}

StagePolicy GenerateField::at_restart(std::string_view stage) const {
    for (const StagePolicy& policy : restart) {
        if (policy.stage.empty() || policy.stage == stage) {
            return policy;
        }
    }
    return {std::string(stage), StageMode::open, {}};
}

}  // namespace kinomtl::config
