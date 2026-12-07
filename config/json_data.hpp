// What the readers of KinoMTL's embedded JSON data files share (a model's known adapters, its
// AdaIN calibration): where a refusal points, the file and then the entry in it, and an object's
// keys checked against the ones it must and may hold.
#pragma once

#include <initializer_list>
#include <string>
#include <string_view>

#include "kinomtl/text/json.hpp"

namespace kinomtl::config {

// Where a message points: the file, and the entry in it, each part after a comma.
struct DataWhere {
    std::string text;

    DataWhere at(std::string_view more) const { return {text + ", " + std::string(more)}; }
    // Throws kinomtl::Error: the place, then `what`.
    [[noreturn]] void fail(std::string_view what) const;
};

// `object`'s members, which must be the `required` ones and any of `optional`. Throws
// kinomtl::Error at `where` for a value that is not an object, an unknown key, a key given twice
// or a required key missing.
void check_data_keys(const text::JsonValue& object, const DataWhere& where,
                     std::initializer_list<std::string_view> required,
                     std::initializer_list<std::string_view> optional = {});

}  // namespace kinomtl::config
