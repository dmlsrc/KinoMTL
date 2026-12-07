#include "kinomtl/text/value.hpp"

#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/toml.hpp"

namespace kinomtl::text {

namespace {

[[noreturn]] void kind_error(const char* wanted) {
    throw Error(std::string("configuration value is not ") + wanted);
}

}  // namespace

Value Value::make_null() {
    Value v;
    v.kind_ = Kind::null;
    return v;
}

Value Value::from_bool(bool value) {
    Value v;
    v.kind_ = Kind::boolean;
    v.boolean_ = value;
    return v;
}

Value Value::from_integer(__int128 value) {
    Value v;
    v.kind_ = Kind::integer;
    v.integer_ = value;
    return v;
}

Value Value::from_real(double value) {
    Value v;
    v.kind_ = Kind::real;
    v.real_ = value;
    return v;
}

Value Value::from_string(std::string_view value) {
    Value v;
    v.kind_ = Kind::string;
    v.string_ = value;
    return v;
}

Value Value::string_or_null(const std::optional<std::string>& value) {
    return value ? from_string(*value) : make_null();
}

Value Value::make_array(std::vector<Value> items) {
    Value v;
    v.kind_ = Kind::array;
    v.items_ = std::move(items);
    return v;
}

Value Value::make_other(std::string type) {
    Value v;
    v.kind_ = Kind::other;
    v.string_ = std::move(type);
    return v;
}

std::string_view Value::type_name() const noexcept {
    switch (kind_) {
        case Kind::null:
            return "null";
        case Kind::boolean:
            return "boolean";
        case Kind::integer:
            return "integer";
        case Kind::real:
            return "float";
        case Kind::string:
            return "string";
        case Kind::other:
            return string_;
        case Kind::array:
            return "array";
        case Kind::table:
            return "table";
    }
    return "value";
}

bool Value::as_bool() const {
    if (kind_ != Kind::boolean) {
        kind_error("a boolean");
    }
    return boolean_;
}

__int128 Value::as_integer() const {
    if (kind_ != Kind::integer) {
        kind_error("an integer");
    }
    return integer_;
}

double Value::as_real() const {
    if (kind_ == Kind::integer) {
        return static_cast<double>(integer_);
    }
    if (kind_ != Kind::real) {
        kind_error("a number");
    }
    return real_;
}

const std::string& Value::as_string() const {
    if (kind_ != Kind::string) {
        kind_error("a string");
    }
    return string_;
}

const std::vector<Value>& Value::items() const {
    if (kind_ != Kind::array) {
        kind_error("an array");
    }
    return items_;
}

std::vector<Value>& Value::items() {
    if (kind_ != Kind::array) {
        kind_error("an array");
    }
    return items_;
}

const std::vector<Value::Member>& Value::members() const {
    if (kind_ != Kind::table) {
        kind_error("a table");
    }
    return members_;
}

const Value* Value::find(std::string_view key) const {
    if (kind_ != Kind::table) {
        return nullptr;
    }
    for (const Member& member : members_) {
        if (member.first == key) {
            return &member.second;
        }
    }
    return nullptr;
}

Value* Value::find(std::string_view key) {
    return const_cast<Value*>(static_cast<const Value*>(this)->find(key));
}

Value& Value::set(std::string_view key, Value value) {
    if (kind_ != Kind::table) {
        kind_error("a table");
    }
    if (Value* existing = find(key)) {
        *existing = std::move(value);
        return *existing;
    }
    members_.emplace_back(std::string(key), std::move(value));
    return members_.back().second;
}

bool Value::erase(std::string_view key) {
    if (kind_ != Kind::table) {
        return false;
    }
    for (auto member = members_.begin(); member != members_.end(); ++member) {
        if (member->first == key) {
            members_.erase(member);
            return true;
        }
    }
    return false;
}

bool Value::operator==(const Value& other) const {
    if (kind_ != other.kind_) {
        return false;
    }
    switch (kind_) {
        case Kind::null:
            return true;
        case Kind::boolean:
            return boolean_ == other.boolean_;
        case Kind::integer:
            return integer_ == other.integer_;
        case Kind::real:
            return real_ == other.real_;
        case Kind::string:
        case Kind::other:
            return string_ == other.string_;
        case Kind::array:
            return items_ == other.items_;
        case Kind::table:
            return members_ == other.members_;
    }
    return false;
}

Value from_toml(const text::TomlValue& value) {
    using Kind = text::TomlValue::Kind;
    switch (value.kind()) {
        case Kind::boolean:
            return Value::from_bool(value.boolean());
        case Kind::integer:
            return Value::from_integer(value.integer());
        case Kind::real:
            return Value::from_real(value.real());
        case Kind::string:
            return Value::from_string(value.string());
        case Kind::offset_datetime:
        case Kind::local_datetime:
            return Value::make_other("date-time");
        case Kind::local_date:
            return Value::make_other("date");
        case Kind::local_time:
            return Value::make_other("time");
        case Kind::array: {
            std::vector<Value> items;
            items.reserve(value.array().size());
            for (const text::TomlValue& item : value.array()) {
                items.push_back(from_toml(item));
            }
            return Value::make_array(std::move(items));
        }
        case Kind::table: {
            Value table;
            for (const auto& [key, item] : value.members()) {
                table.set(key, from_toml(item));
            }
            return table;
        }
    }
    return Value::make_null();
}

Value from_json(const JsonValue& value) {
    using Kind = JsonValue::Kind;
    switch (value.kind()) {
        case Kind::null:
            return Value::make_null();
        case Kind::boolean:
            return Value::from_bool(value.boolean());
        case Kind::integer:
            return Value::from_integer(value.wide_integer());
        case Kind::real:
            return Value::from_real(value.real());
        case Kind::string:
            return Value::from_string(value.string());
        case Kind::array: {
            std::vector<Value> items;
            items.reserve(value.array().size());
            for (const JsonValue& item : value.array()) {
                items.push_back(from_json(item));
            }
            return Value::make_array(std::move(items));
        }
        case Kind::object: {
            Value table;
            for (const auto& [key, item] : value.members()) {
                table.set(key, from_json(item));
            }
            return table;
        }
    }
    return Value::make_null();
}

Value merged(const Value& lower, const Value& higher) {
    if (!lower.is(Value::Kind::table) || !higher.is(Value::Kind::table)) {
        return higher;
    }
    Value out = lower;
    for (const auto& [key, value] : higher.members()) {
        const Value* below = out.find(key);
        out.set(key, below != nullptr ? merged(*below, value) : value);
    }
    return out;
}

}  // namespace kinomtl::text
