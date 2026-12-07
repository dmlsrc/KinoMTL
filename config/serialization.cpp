#include "config/serialization.hpp"

#include <charconv>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "config/generate_config.hpp"
#include "config/layer_rules.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::config {

namespace {

enum class Storage { json, toml, decode };

text::Value stored_values(text::Value value, Storage storage) {
    using Kind = text::Value::Kind;
    const bool encode = storage != Storage::decode;
    if (storage == Storage::toml && value.is(Kind::null)) {
        text::Value tag;
        tag.set("$clear", text::Value::from_bool(true));
        return tag;
    }
    if (encode && value.is(Kind::string) && !text::is_valid_utf8(value.as_string())) {
        constexpr std::string_view digits = "0123456789abcdef";
        std::string hex;
        for (const unsigned char byte : value.as_string()) {
            hex += digits[byte >> 4];
            hex += digits[byte & 15];
        }
        text::Value tag;
        tag.set("$bytes", text::Value::from_string(std::move(hex)));
        return tag;
    }
    if (value.is(Kind::table)) {
        if (const text::Value* tag = value.find("$clear")) {
            if (encode) {
                throw Error("$clear is reserved for a stored option clear");
            }
            if (value.members().size() != 1 || !tag->is(Kind::boolean) || !tag->as_bool()) {
                throw Error("a $clear table must contain only $clear = true");
            }
            return text::Value::make_null();
        }
        if (const text::Value* tag = value.find("$bytes")) {
            if (encode) {
                throw Error("$bytes is reserved for a stored byte string");
            }
            if (value.members().size() != 1 || !tag->is(Kind::string)) {
                throw Error("a $bytes table must contain only a hexadecimal string");
            }
            const std::string& hex = tag->as_string();
            if (hex.size() % 2 != 0) {
                throw Error("a $bytes string must contain two hex digits per byte");
            }
            std::string bytes;
            for (std::size_t at = 0; at < hex.size(); at += 2) {
                unsigned byte = 0;
                const auto pair = std::string_view(hex).substr(at, 2);
                const char* end = std::to_address(pair.end());
                const auto result = std::from_chars(pair.data(), end, byte, 16);
                if (result.ec != std::errc() || result.ptr != end) {
                    throw Error("a $bytes string must contain two hex digits per byte");
                }
                bytes += static_cast<char>(byte);
            }
            return text::Value::from_string(std::move(bytes));
        }
        for (const auto& [key, saved] : value.members()) {
            text::Value* member = value.find(key);
            *member = stored_values(std::move(*member), storage);
        }
    } else if (value.is(Kind::array)) {
        for (text::Value& item : value.items()) {
            item = stored_values(std::move(item), storage);
        }
    }
    return value;
}

}  // namespace

text::Value encode_stored_values(text::Value value) {
    return stored_values(std::move(value), Storage::json);
}

text::Value decode_stored_values(text::Value value) {
    return stored_values(std::move(value), Storage::decode);
}

text::Value encode_config_values(const GenerateConfiguration& configuration, text::Value values) {
    drop_inactive_output_naming(values);
    std::vector<std::string> cleared;
    for (const auto& [name, value] : values.members()) {
        if (value.is(VKind::null) && !configuration.authored_file_clears.contains(name)) {
            cleared.push_back(name);
        }
    }
    for (const std::string& name : cleared) {
        values.erase(name);
    }
    const Model& model = *configuration.model;
    const text::Value below = text::merged(configuration.environment, configuration.saved);
    // A clear can affect the ownership of other settings. Recheck the omitted clears when the
    // replay needs a marker so all the inherited values that can resurface stay cleared.
    while (!cleared.empty()) {
        text::Value replay = values;
        apply_rules(model, Admission{}, replay, nullptr, true, &below);
        const text::Value effective = effective_values(model, text::merged(below, replay));
        if (std::erase_if(cleared, [&](const std::string& name) {
                if (given(effective, name) == nullptr) {
                    return false;
                }
                values.set(name, text::Value::make_null());
                return true;
            }) == 0) {
            break;
        }
    }
    return stored_values(std::move(values), Storage::toml);
}

}  // namespace kinomtl::config
