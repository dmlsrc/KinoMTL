#include "kinomtl/text/unicode.hpp"

#include <algorithm>
#include <format>
#include <iterator>
#include <span>

#include "kinomtl/error.hpp"

namespace kinomtl::text {

namespace {

char lower(char c) noexcept { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

// The zero of each run of ten non-ASCII decimal digits in Unicode 17.0, each run ascending from its
// zero.
constexpr char32_t kDecimalZeros[] = {
    0x660,   0x6F0,   0x7C0,   0x966,   0x9E6,   0xA66,   0xAE6,   0xB66,   0xBE6,   0xC66,
    0xCE6,   0xD66,   0xDE6,   0xE50,   0xED0,   0xF20,   0x1040,  0x1090,  0x17E0,  0x1810,
    0x1946,  0x19D0,  0x1A80,  0x1A90,  0x1B50,  0x1BB0,  0x1C40,  0x1C50,  0xA620,  0xA8D0,
    0xA900,  0xA9D0,  0xA9F0,  0xAA50,  0xABF0,  0xFF10,  0x104A0, 0x10D30, 0x10D40, 0x11066,
    0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x116D0, 0x116DA,
    0x11730, 0x118E0, 0x11950, 0x11BF0, 0x11C50, 0x11D50, 0x11DA0, 0x11DE0, 0x11F50, 0x16130,
    0x16A60, 0x16AC0, 0x16B50, 0x16D70, 0x1CCF0, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6,
    0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1, 0x1E950, 0x1FBF0,
};

// The UTF-8 sequence at text[at]: a well-formed one's code point and length; for one that is not, a
// length of 0, where its error ends (one past the last byte the error names) and the reason.
struct Sequence {
    char32_t code = 0;
    std::size_t length = 0;
    std::size_t error_end = 0;
    const char* reason = nullptr;
};

Sequence sequence_at(std::string_view text, std::size_t at) noexcept {
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(text[i]); };
    const unsigned char first = byte(at);
    if (first < 0x80) {
        return {first, 1};
    }
    std::size_t length = 0;
    char32_t code = 0;
    unsigned char low = 0x80;  // the second byte's range
    unsigned char high = 0xBF;
    if (first >= 0xC2 && first <= 0xDF) {
        length = 2;
        code = first & 0x1F;
    } else if (first >= 0xE0 && first <= 0xEF) {
        length = 3;
        code = first & 0x0F;
        low = first == 0xE0 ? 0xA0 : 0x80;
        high = first == 0xED ? 0x9F : 0xBF;
    } else if (first >= 0xF0 && first <= 0xF4) {
        length = 4;
        code = first & 0x07;
        low = first == 0xF0 ? 0x90 : 0x80;
        high = first == 0xF4 ? 0x8F : 0xBF;
    } else {
        return {0, 0, at + 1, "invalid start byte"};
    }
    for (std::size_t k = 1; k < length; ++k) {
        if (at + k >= text.size()) {
            return {0, 0, text.size(), "incomplete sequence"};
        }
        const unsigned char next = byte(at + k);
        const bool valid = k == 1 ? next >= low && next <= high : (next & 0xC0) == 0x80;
        if (!valid) {
            return {0, 0, at + k, "invalid continuation byte"};
        }
        code = (code << 6) | (next & 0x3F);
    }
    return {code, length};
}

// Decodes `bytes` strictly into `out` when it is given; throws, naming the first sequence that is
// not UTF-8, its position and the reason.
void decode_strictly(std::string_view bytes, std::u32string* out) {
    for (std::size_t at = 0; at < bytes.size();) {
        const Sequence sequence = sequence_at(bytes, at);
        if (sequence.length == 0) {
            std::string where;
            if (sequence.error_end - at == 1) {
                where = std::format("byte {:d}", at);
            } else {
                where = std::format("bytes {:d}-{:d}", at, sequence.error_end - 1);
            }
            std::string shown;
            for (std::size_t i = at; i < sequence.error_end; ++i) {
                shown += std::format("\\x{:02x}", static_cast<unsigned char>(bytes[i]));
            }
            throw Error(std::string("invalid UTF-8 at ") + where + " (" + shown +
                        "): " + sequence.reason);
        }
        if (out != nullptr) {
            out->push_back(sequence.code);
        }
        at += sequence.length;
    }
}

}  // namespace

std::optional<char32_t> next_code_point(std::string_view text, std::size_t& at) noexcept {
    const Sequence sequence = sequence_at(text, at);
    if (sequence.length == 0) {
        ++at;
        return std::nullopt;
    }
    at += sequence.length;
    return sequence.code;
}

std::u32string decode_utf8(std::string_view bytes) {
    std::u32string text;
    text.reserve(bytes.size());
    decode_strictly(bytes, &text);
    return text;
}

void check_utf8(std::string_view bytes) { decode_strictly(bytes, nullptr); }

bool is_valid_utf8(std::string_view bytes) noexcept {
    for (std::size_t at = 0; at < bytes.size();) {
        const Sequence sequence = sequence_at(bytes, at);
        if (sequence.length == 0) {
            return false;
        }
        at += sequence.length;
    }
    return true;
}

void append_utf8(std::string& out, char32_t code) {
    if (code < 0x80) {
        out.push_back(static_cast<char>(code));
    } else if (code < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (code >> 12)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (code >> 18)));
        out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
}

bool is_white_space(char32_t c) noexcept {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 ||
           c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
           c == 0x202F || c == 0x205F || c == 0x3000;
}

std::string_view strip_white_space(std::string_view text) {
    std::size_t begin = text.size();
    std::size_t end = 0;
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t start = at;
        const std::optional<char32_t> point = next_code_point(text, at);
        if (!point || !is_white_space(*point)) {
            begin = std::min(begin, start);
            end = at;
        }
    }
    return begin < end ? text.substr(begin, end - begin) : text.substr(0, 0);
}

int decimal_digit(char32_t code) noexcept {
    if (code >= U'0' && code <= U'9') {
        return static_cast<int>(code - U'0');
    }
    const std::span zeros(kDecimalZeros);
    const auto after = std::upper_bound(zeros.begin(), zeros.end(), code);
    if (after == zeros.begin()) {
        return -1;
    }
    const char32_t zero = *std::prev(after);
    return code - zero < 10 ? static_cast<int>(code - zero) : -1;
}

std::string ascii_lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), lower);
    return out;
}

std::string_view ascii_trim(std::string_view text) noexcept {
    constexpr std::string_view kSpaces = " \t\n\v\f\r";
    const std::size_t begin = text.find_first_not_of(kSpaces);
    if (begin == std::string_view::npos) {
        return text.substr(0, 0);
    }
    return text.substr(begin, text.find_last_not_of(kSpaces) + 1 - begin);
}

}  // namespace kinomtl::text
