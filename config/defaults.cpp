#include "config/defaults.hpp"

#include <utility>

#include "config/admission.hpp"
#include "config/user_paths.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/toml.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

// A field's record value, typed: a number as a float, a path as expand_user spells it, a seed
// as an integer.
text::Value typed(const GenerateField& field, const text::Value& value) {
    switch (field.type) {
        case FieldType::number:
        case FieldType::choice_or_number:
            return value.is(VKind::integer) ? text::Value::from_real(value.as_real()) : value;
        case FieldType::numbers: {
            std::vector<text::Value> items;
            for (const text::Value& item : value.items()) {
                items.push_back(item.is(VKind::integer) ? text::Value::from_real(item.as_real())
                                                        : item);
            }
            return text::Value::make_array(std::move(items));
        }
        case FieldType::path:
            return text::Value::from_string(expand_user(value.as_string()).string());
        case FieldType::seed:
            return text::Value::from_integer(static_cast<__int128>(seed_of(value)));
        case FieldType::onset_trim:
            return text::Value::from_string(onset_text(Admission{}, value, ""));
        default:
            return value;
    }
}

std::uint64_t seed_of(const text::Value& value) {
    return value.is(VKind::integer) ? static_cast<std::uint64_t>(value.as_integer())
                                    : *text::unsigned_text(value.as_string());
}

text::Value default_of(const GenerateField& field) {
    if (field.default_toml.empty()) {
        return text::Value::make_null();
    }
    return text::from_toml(*text::parse_toml("v = " + std::string(field.default_toml)).find("v"));
}

}  // namespace kinomtl::config
