#include "config/json_data.hpp"

#include <algorithm>
#include <set>

#include "kinomtl/error.hpp"

namespace kinomtl::config {

void DataWhere::fail(std::string_view what) const { throw Error(text + ": " + std::string(what)); }

void check_data_keys(const text::JsonValue& object, const DataWhere& where,
                     std::initializer_list<std::string_view> required,
                     std::initializer_list<std::string_view> optional) {
    if (!object.is(text::JsonValue::Kind::object)) {
        where.fail("not an object");
    }
    std::set<std::string> seen;
    for (const auto& [key, value] : object.members()) {
        const bool listed =
            std::ranges::contains(required, key) || std::ranges::contains(optional, key);
        if (!listed) {
            where.fail("unknown key \"" + key + "\"");
        }
        if (!seen.insert(key).second) {
            where.fail("key \"" + key + "\" twice");
        }
    }
    for (const std::string_view key : required) {
        if (!seen.contains(std::string(key))) {
            where.fail("no key \"" + std::string(key) + "\"");
        }
    }
}

}  // namespace kinomtl::config
