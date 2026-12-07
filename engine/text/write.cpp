#include "kinomtl/text/write.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <optional>
#include <utility>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::text {

namespace {

bool bare_key(std::string_view key) {
    if (key.empty()) {
        return false;
    }
    for (const char c : key) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::string key_text(std::string_view key) {
    return bare_key(key) ? std::string(key) : quoted(key);
}

// A control character a multi-line literal string cannot hold.
bool literal_control(unsigned char c) {
    return (c <= 0x08) || (c >= 0x0b && c <= 0x1f) || c == 0x7f;
}

bool has_content(const Value& table) {
    for (const auto& [key, value] : table.members()) {
        if (!value.is(Value::Kind::table) || has_content(value)) {
            return true;
        }
    }
    return false;
}

void json_value(std::string& out, const Value& value, JsonLayout layout, int depth) {
    const bool indented = layout == JsonLayout::indented;
    const auto open = [&](int level) {
        if (indented) {
            out += '\n';
            out.append(static_cast<std::size_t>(2 * level), ' ');
        }
    };
    switch (value.kind()) {
        case Value::Kind::null:
            out += "null";
            return;
        case Value::Kind::boolean:
            out += value.as_bool() ? "true" : "false";
            return;
        case Value::Kind::integer:
            out += decimal(value.as_integer());
            return;
        case Value::Kind::real: {
            const double x = value.as_real();
            if (!std::isfinite(x)) {
                throw Error("JSON cannot store a non-finite number");
            }
            out += toml_float(x);
            return;
        }
        case Value::Kind::string:
            out += quoted(value.as_string());
            return;
        case Value::Kind::array: {
            if (value.items().empty()) {
                out += "[]";
                return;
            }
            out += '[';
            for (std::size_t i = 0; i < value.items().size(); ++i) {
                out += i > 0 ? "," : "";
                open(depth + 1);
                json_value(out, value.items()[i], layout, depth + 1);
            }
            open(depth);
            out += ']';
            return;
        }
        case Value::Kind::table: {
            if (value.members().empty()) {
                out += "{}";
                return;
            }
            std::vector<const Value::Member*> members;
            for (const Value::Member& member : value.members()) {
                members.push_back(&member);
            }
            // Keys in code point order, which is UTF-8's byte order.
            std::sort(
                members.begin(), members.end(),
                [](const Value::Member* a, const Value::Member* b) { return a->first < b->first; });
            out += '{';
            for (std::size_t i = 0; i < members.size(); ++i) {
                out += i > 0 ? "," : "";
                open(depth + 1);
                out += quoted(members[i]->first);
                out += indented ? ": " : ":";
                json_value(out, members[i]->second, layout, depth + 1);
            }
            open(depth);
            out += '}';
            return;
        }
        case Value::Kind::other:
            break;
    }
    throw Error("JSON has no " + std::string(value.type_name()) + " to write");
}

}  // namespace

std::string toml_float(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value < 0 ? "-inf" : "inf";
    }
    std::string text = shortest(value);
    if (text.find_first_of(".eE") == std::string::npos) {
        text += ".0";
    }
    return text;
}

std::string quoted(std::string_view text) {
    check_utf8(text);
    std::string out = "\"";
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case 0x7f:
                out += "\\u007F";
                break;
            default:
                if (c < 0x20) {
                    out += std::format("\\u{:04x}", static_cast<unsigned>(c));
                } else {
                    out.push_back(ch);
                }
        }
    }
    return out + "\"";
}

namespace {

// A string as a message shows it, in TOML's double quotes: the quote and backslash escaped, \b,
// \t, \n, \f and \r as such, every other character a message does not show as it is
// (shown_as_is) as \uNNNN or \UNNNNNNNN, as TOML reads them, and a byte that is not UTF-8 as \xNN.
std::string shown_string(std::string_view text) {
    std::string out = "\"";
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t start = at;
        const std::optional<char32_t> point = next_code_point(text, at);
        if (!point) {
            out += std::format("\\x{:02x}", static_cast<unsigned char>(text[start]));
            continue;
        }
        const char32_t c = *point;
        const char* named = c == U'"'    ? "\\\""
                            : c == U'\\' ? "\\\\"
                            : c == U'\b' ? "\\b"
                            : c == U'\t' ? "\\t"
                            : c == U'\n' ? "\\n"
                            : c == U'\f' ? "\\f"
                            : c == U'\r' ? "\\r"
                                         : nullptr;
        if (named != nullptr) {
            out += named;
        } else if (!shown_as_is(c)) {
            out += c <= 0xFFFF ? std::format("\\u{:04x}", static_cast<unsigned>(c))
                               : std::format("\\U{:08x}", static_cast<unsigned>(c));
        } else {
            out.append(text.substr(start, at - start));
        }
    }
    return out + "\"";
}

}  // namespace

std::string shown_value(const Value& value) {
    switch (value.kind()) {
        case Value::Kind::null:
            return "null";
        case Value::Kind::other:
            return "a " + std::string(value.type_name());
        case Value::Kind::integer:
            return decimal(value.as_integer());
        case Value::Kind::string:
            return shown_string(value.as_string());
        case Value::Kind::array: {
            std::vector<std::string> parts;
            for (const Value& item : value.items()) {
                parts.push_back(shown_value(item));
            }
            return "[" + join(parts, ", ") + "]";
        }
        case Value::Kind::table: {
            std::vector<std::string> parts;
            for (const auto& [key, member] : value.members()) {
                parts.push_back(key_text(key) + " = " + shown_value(member));
            }
            return parts.empty() ? "{}" : "{ " + join(parts, ", ") + " }";
        }
        case Value::Kind::boolean:
        case Value::Kind::real:
            break;
    }
    return dump_value(value, false, false);
}

std::string dump_value(const Value& value, bool multiline, bool stringify_large_int) {
    switch (value.kind()) {
        case Value::Kind::boolean:
            return value.as_bool() ? "true" : "false";
        case Value::Kind::string: {
            const std::string& text = value.as_string();
            check_utf8(text);
            if (multiline && text.find("'''") == std::string::npos) {
                bool control = false;
                for (const char c : text) {
                    control = control || literal_control(static_cast<unsigned char>(c));
                }
                if (!control) {
                    return "'''\n" + text + "\n'''";
                }
            }
            return quoted(text);
        }
        case Value::Kind::integer: {
            const __int128 n = value.as_integer();
            constexpr __int128 low = -(static_cast<__int128>(1) << 63);
            constexpr __int128 high = (static_cast<__int128>(1) << 63) - 1;
            if (n < low || n > high) {
                if (stringify_large_int) {
                    return quoted(decimal(n));
                }
                throw Error("integer " + decimal(n) + " is outside TOML's signed 64-bit range");
            }
            return decimal(n);
        }
        case Value::Kind::real:
            return toml_float(value.as_real());
        case Value::Kind::array: {
            std::vector<std::string> parts;
            for (const Value& item : value.items()) {
                parts.push_back(dump_value(item, false, stringify_large_int));
            }
            return "[" + join(parts, ", ") + "]";
        }
        case Value::Kind::table: {
            std::vector<std::string> parts;
            for (const auto& [key, item] : value.members()) {
                parts.push_back(key_text(key) + " = " +
                                dump_value(item, false, stringify_large_int));
            }
            return "{ " + join(parts, ", ") + " }";
        }
        case Value::Kind::null:
        case Value::Kind::other:
            break;
    }
    throw Error("TOML has no " + std::string(value.type_name()) + " to write");
}

std::string dump_config(const Value& root, const std::set<std::string>& multiline,
                        const std::set<std::string>& stringify) {
    std::vector<std::vector<std::string>> blocks;
    const auto assignment = [&](const std::string& path, std::string_view key, const Value& v) {
        return key_text(key) + " = " +
               dump_value(v, multiline.contains(path), stringify.contains(path));
    };
    std::vector<std::string> root_values;
    for (const auto& [key, value] : root.members()) {
        if (!value.is(Value::Kind::table)) {
            root_values.push_back(assignment(key, key, value));
        }
    }
    if (!root_values.empty()) {
        blocks.push_back(std::move(root_values));
    }
    // collect(): a table's own values under its header, then its subtables.
    const auto collect = [&](const auto& self, const std::vector<std::string>& path,
                             const Value& table) -> void {
        if (!has_content(table)) {
            return;
        }
        const std::string dotted = join(path, ".");
        std::vector<std::string> direct;
        for (const auto& [key, value] : table.members()) {
            if (!value.is(Value::Kind::table)) {
                direct.push_back(assignment(dotted + "." + key, key, value));
            }
        }
        if (!direct.empty()) {
            std::vector<std::string> header;
            for (const std::string& part : path) {
                header.push_back(key_text(part));
            }
            direct.insert(direct.begin(), "[" + join(header, ".") + "]");
            blocks.push_back(std::move(direct));
        }
        for (const auto& [key, value] : table.members()) {
            if (value.is(Value::Kind::table)) {
                std::vector<std::string> deeper = path;
                deeper.push_back(key);
                self(self, deeper, value);
            }
        }
    };
    for (const auto& [key, value] : root.members()) {
        if (value.is(Value::Kind::table)) {
            collect(collect, {key}, value);
        }
    }
    std::vector<std::string> rendered;
    for (const std::vector<std::string>& block : blocks) {
        rendered.push_back(join(block, "\n"));
    }
    return join(rendered, "\n\n") + "\n";
}

std::string dump_json(const Value& value, JsonLayout layout) {
    std::string out;
    json_value(out, value, layout, 0);
    return out;
}

}  // namespace kinomtl::text
