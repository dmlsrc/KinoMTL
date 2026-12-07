// A value tree, read from TOML or JSON and written as either (write.hpp): TOML's types, and null,
// which the configuration writes where a layer clears a value a lower layer gave. A table keeps
// its keys in the order they were first set.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kinomtl/text/json.hpp"
#include "kinomtl/text/toml.hpp"

namespace kinomtl::text {

class Value {
   public:
    enum class Kind : std::uint8_t { null, boolean, integer, real, string, other, array, table };
    using Member = std::pair<std::string, Value>;

    Value() = default;  // an empty table

    static Value make_null();
    static Value from_bool(bool value);
    static Value from_integer(__int128 value);
    static Value from_real(double value);
    static Value from_string(std::string_view value);
    // A string, or null for none.
    static Value string_or_null(const std::optional<std::string>& value);
    static Value make_array(std::vector<Value> items = {});
    // A value no field takes, a TOML date, time or date-time, known by its type's name.
    static Value make_other(std::string type);

    Kind kind() const noexcept { return kind_; }
    bool is(Kind kind) const noexcept { return kind_ == kind; }
    // The type's name as TOML names it, and null: null, boolean, integer, float, string, date,
    // time, date-time, array or table.
    std::string_view type_name() const noexcept;

    // Each throws kinomtl::Error for a value of another kind.
    bool as_bool() const;
    __int128 as_integer() const;
    double as_real() const;  // a float, or an integer rounded to the nearest double
    const std::string& as_string() const;
    const std::vector<Value>& items() const;
    std::vector<Value>& items();
    const std::vector<Member>& members() const;

    // A table's member, or nullptr when it has none or is not a table.
    const Value* find(std::string_view key) const;
    Value* find(std::string_view key);
    // Sets a table's member in place, or appends it.
    Value& set(std::string_view key, Value value);
    bool erase(std::string_view key);

    bool operator==(const Value& other) const;

   private:
    Kind kind_ = Kind::table;
    bool boolean_ = false;
    __int128 integer_ = 0;
    double real_ = 0.0;
    std::string string_;  // a string's text, or another value's type name
    std::vector<Value> items_;
    std::vector<Member> members_;
};

// A TOML document's values, its dates and times as other values.
Value from_toml(const text::TomlValue& value);

// A JSON document's values: a name an object repeats keeps its first place and its last value.
Value from_json(const JsonValue& value);

// Tables merge key by key, recursively; any other value, null included, replaces the lower one.
// Keys keep the lower table's order, new ones after.
Value merged(const Value& lower, const Value& higher);

}  // namespace kinomtl::text
