#include "kinomtl/text/strings.hpp"

#include <algorithm>
#include <format>
#include <optional>

#include "kinomtl/text/unicode.hpp"

namespace kinomtl::text {

// Unassigned code points outside these ranges are shown as they are.
bool shown_as_is(char32_t c) noexcept {
    if (c < 0x20 || c == 0x7F || (c >= 0x80 && c <= 0xA0) || c == 0xAD) {
        return false;
    }
    if (c == 0x1680 || c == 0x180E || (c >= 0x2000 && c <= 0x200F) ||
        (c >= 0x2028 && c <= 0x202F) || (c >= 0x205F && c <= 0x206F) || c == 0x3000) {
        return false;
    }
    if ((c >= 0xD800 && c <= 0xF8FF) || c == 0xFEFF || (c >= 0xFFF9 && c <= 0xFFFB) ||
        c >= 0xF0000) {
        return false;
    }
    return !(c == 0xE0001 || (c >= 0xE0020 && c <= 0xE007F));
}

std::string shown_quoted(std::string_view text) {
    const bool single = text.find('\'') != std::string_view::npos;
    const bool dual = text.find('"') != std::string_view::npos;
    const char quote = single && !dual ? '"' : '\'';
    std::string out(1, quote);
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t start = at;
        const std::optional<char32_t> point = next_code_point(text, at);
        if (!point) {
            out += std::format("\\x{:02x}", static_cast<unsigned char>(text[start]));
            continue;
        }
        const char32_t c = *point;
        if (c == static_cast<char32_t>(quote) || c == U'\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == U'\t') {
            out += "\\t";
        } else if (c == U'\n') {
            out += "\\n";
        } else if (c == U'\r') {
            out += "\\r";
        } else if (shown_as_is(c)) {
            out.append(text.substr(start, at - start));
        } else {
            const auto value = static_cast<unsigned>(c);
            if (c <= 0xFF) {
                out += std::format("\\x{:02x}", value);
            } else if (c <= 0xFFFF) {
                out += std::format("\\u{:04x}", value);
            } else {
                out += std::format("\\U{:08x}", value);
            }
        }
    }
    out.push_back(quote);
    return out;
}

std::string display_bytes(std::string_view text) {
    std::string out;
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t start = at;
        if (next_code_point(text, at)) {
            out.append(text.substr(start, at - start));
        } else {
            out += std::format("\\x{:02x}", static_cast<unsigned char>(text[start]));
        }
    }
    return out;
}

std::string shown(std::string_view text) {
    const bool plain =
        !text.empty() && text.front() != ' ' && text.back() != ' ' &&
        std::all_of(text.begin(), text.end(), [](char c) { return c >= ' ' && c <= '~'; });
    return plain ? std::string(text) : shown_quoted(text);
}

std::string join(const std::vector<std::string>& parts, std::string_view separator) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        out += (i > 0 ? std::string(separator) : std::string()) + parts[i];
    }
    return out;
}

// `names` as a message lists them: "a", "a or b", "a, b or c".
std::string either(const std::vector<std::string>& names) {
    std::string out;
    for (std::size_t i = 0; i < names.size(); ++i) {
        out += (i == 0 ? "" : i + 1 == names.size() ? " or " : ", ") + names[i];
    }
    return out;
}

// `text` cut at each comma, each piece kept as written, empty ones included.
std::vector<std::string_view> split_commas(std::string_view text) {
    std::vector<std::string_view> parts;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = text.find(',', start);
        parts.push_back(text.substr(
            start, comma == std::string_view::npos ? std::string_view::npos : comma - start));
        if (comma == std::string_view::npos) {
            return parts;
        }
        start = comma + 1;
    }
}

std::string sentence(std::string_view fragment) {
    std::string out(fragment);
    if (!out.empty() && out.front() >= 'a' && out.front() <= 'z') {
        out.front() = static_cast<char>(out.front() - 'a' + 'A');
    }
    if (!out.ends_with('.')) {
        out += '.';
    }
    return out;
}

std::string wrap_words(std::span<const std::string> words, std::size_t width,
                       std::string_view first, std::string_view indent) {
    std::string out(first);
    std::size_t line = first.size();
    bool fresh = true;  // nothing on this line yet but its lead
    for (const std::string& word : words) {
        if (!fresh && line + 1 + word.size() > width) {
            out += "\n";
            out += indent;
            line = indent.size();
            fresh = true;
        }
        if (!fresh) {
            out += " ";
            ++line;
        }
        out += word;
        line += word.size();
        fresh = false;
    }
    return out;
}

std::string wrap(std::string_view text, std::size_t width, std::string_view prefix) {
    std::vector<std::string> words;
    while (!text.empty()) {
        const std::size_t space = text.find(' ');
        words.emplace_back(text.substr(0, space));
        text = space == std::string_view::npos ? std::string_view() : text.substr(space + 1);
    }
    return wrap_words(words, width, prefix, prefix) + "\n";
}

}  // namespace kinomtl::text
