#include "kinomtl/text/json.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <memory>
#include <system_error>

#include "kinomtl/error.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::text {

namespace {

constexpr int kMaxDepth = 256;

[[noreturn]] void kind_error(const char* wanted) {
    throw Error(std::string("JSON: the value is not ") + wanted);
}

}  // namespace

bool JsonValue::boolean() const {
    if (kind_ != Kind::boolean) {
        kind_error("true or false");
    }
    return boolean_;
}

std::int64_t JsonValue::integer() const {
    if (kind_ != Kind::integer) {
        kind_error("an integer");
    }
    if (integer_ < std::numeric_limits<std::int64_t>::min() ||
        integer_ > std::numeric_limits<std::int64_t>::max()) {
        kind_error("an integer inside 64 bits");
    }
    return static_cast<std::int64_t>(integer_);
}

__int128 JsonValue::wide_integer() const {
    if (kind_ != Kind::integer) {
        kind_error("an integer");
    }
    return integer_;
}

double JsonValue::real() const {
    if (kind_ == Kind::integer) {
        return static_cast<double>(integer_);
    }
    if (kind_ != Kind::real) {
        kind_error("a number");
    }
    return real_;
}

const std::string& JsonValue::string() const {
    if (kind_ != Kind::string) {
        kind_error("a string");
    }
    return string_;
}

const std::vector<JsonValue>& JsonValue::array() const {
    if (kind_ != Kind::array) {
        kind_error("an array");
    }
    return array_;
}

const std::vector<JsonValue::Member>& JsonValue::members() const {
    if (kind_ != Kind::object) {
        kind_error("an object");
    }
    return members_;
}

const JsonValue* JsonValue::find(std::string_view name) const {
    if (kind_ != Kind::object) {
        return nullptr;
    }
    for (auto member = members_.rbegin(); member != members_.rend(); ++member) {
        if (member->first == name) {
            return &member->second;
        }
    }
    return nullptr;
}

bool JsonValue::truthy() const noexcept {
    switch (kind_) {
        case Kind::null:
            return false;
        case Kind::boolean:
            return boolean_;
        case Kind::integer:
            return integer_ != 0;
        case Kind::real:
            return real_ != 0.0;
        case Kind::string:
            return !string_.empty();
        case Kind::array:
            return !array_.empty();
        case Kind::object:
            return !members_.empty();
    }
    return false;
}

class JsonParser {
   public:
    JsonParser(std::span<const std::byte> document,
               std::span<const std::vector<std::string_view>> skip)
        : text_(reinterpret_cast<const char*>(document.data()), document.size()), skip_(skip) {}

    JsonValue parse() {
        // A UTF-8 byte order mark before the document marks its encoding; it is not text.
        if (text_.starts_with("\xef\xbb\xbf")) {
            at_ = 3;
        }
        JsonValue root;
        whitespace();
        value(&root, 0);
        whitespace();
        if (at_ != text_.size()) {
            fail("extra data after the value");
        }
        return root;
    }

   private:
    [[noreturn]] void fail(const std::string& what) const {
        throw Error("JSON: " + what + " at byte " + std::to_string(at_));
    }

    char peek() const { return at_ < text_.size() ? text_[at_] : '\0'; }

    void whitespace() {
        while (at_ < text_.size() && (text_[at_] == ' ' || text_[at_] == '\t' ||
                                      text_[at_] == '\n' || text_[at_] == '\r')) {
            ++at_;
        }
    }

    void expect(char c) {
        if (peek() != c || at_ >= text_.size()) {
            fail(std::string("expected '") + c + "'");
        }
        ++at_;
    }

    void literal(std::string_view word) {
        if (text_.substr(at_, word.size()) != word) {
            fail("an invalid value");
        }
        at_ += word.size();
    }

    // Whether the member at path_ is one to leave out.
    bool skipped() const {
        for (const std::vector<std::string_view>& path : skip_) {
            if (path.size() == path_.size() &&
                std::equal(path.begin(), path.end(), path_.begin())) {
                return true;
            }
        }
        return false;
    }

    // Parses a value into `out`, or checks it and keeps nothing when `out` is null.
    void value(JsonValue* out, int depth) {
        if (depth > kMaxDepth) {
            fail("nesting deeper than " + std::to_string(kMaxDepth));
        }
        switch (peek()) {
            case '{':
                object(out, depth);
                return;
            case '[':
                array(out, depth);
                return;
            case '"':
                if (out != nullptr) {
                    out->kind_ = JsonValue::Kind::string;
                    string(&out->string_);
                } else {
                    string(nullptr);
                }
                return;
            case 't':
                literal("true");
                if (out != nullptr) {
                    out->kind_ = JsonValue::Kind::boolean;
                    out->boolean_ = true;
                }
                return;
            case 'f':
                literal("false");
                if (out != nullptr) {
                    out->kind_ = JsonValue::Kind::boolean;
                    out->boolean_ = false;
                }
                return;
            case 'n':
                literal("null");
                if (out != nullptr) {
                    out->kind_ = JsonValue::Kind::null;
                }
                return;
            default:
                number(out);
        }
    }

    void object(JsonValue* out, int depth) {
        expect('{');
        if (out != nullptr) {
            out->kind_ = JsonValue::Kind::object;
        }
        whitespace();
        if (peek() == '}') {
            ++at_;
            return;
        }
        while (true) {
            whitespace();
            if (peek() != '"') {
                fail("expected a member name");
            }
            if (out == nullptr) {
                // Nothing under a value being left out is kept, so its names need no path.
                string(nullptr);
                whitespace();
                expect(':');
                whitespace();
                value(nullptr, depth + 1);
            } else {
                std::string name;
                string(&name);
                whitespace();
                expect(':');
                whitespace();
                path_.push_back(name);
                if (!skipped()) {
                    out->members_.emplace_back(std::move(name), JsonValue());
                    value(&out->members_.back().second, depth + 1);
                } else {
                    value(nullptr, depth + 1);
                }
                path_.pop_back();
            }
            whitespace();
            if (peek() == ',') {
                ++at_;
                continue;
            }
            expect('}');
            return;
        }
    }

    void array(JsonValue* out, int depth) {
        expect('[');
        if (out != nullptr) {
            out->kind_ = JsonValue::Kind::array;
        }
        whitespace();
        if (peek() == ']') {
            ++at_;
            return;
        }
        // Array items have no member name, so nothing under them is ever left out.
        path_.emplace_back();
        while (true) {
            whitespace();
            if (out != nullptr) {
                out->array_.emplace_back();
                value(&out->array_.back(), depth + 1);
            } else {
                value(nullptr, depth + 1);
            }
            whitespace();
            if (peek() == ',') {
                ++at_;
                continue;
            }
            expect(']');
            path_.pop_back();
            return;
        }
    }

    unsigned hex4() {
        if (at_ + 4 > text_.size()) {
            fail("a truncated \\u escape");
        }
        unsigned value = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = text_[at_++];
            value <<= 4;
            if (c >= '0' && c <= '9') {
                value |= static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<unsigned>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<unsigned>(c - 'A' + 10);
            } else {
                fail("an invalid \\u escape");
            }
        }
        return value;
    }

    // One UTF-8 character of a string's raw text, checked as next_code_point reads it
    // (kinomtl/text/unicode.hpp): no stray continuation or invalid first byte, nothing truncated,
    // overlong, a surrogate or past U+10FFFF.
    void raw_character(std::string* out) {
        std::size_t next = at_;
        if (!next_code_point(text_, next)) {
            fail("invalid UTF-8");
        }
        if (out != nullptr) {
            out->append(text_.substr(at_, next - at_));
        }
        at_ = next;
    }

    // A string into `out`, or checked and kept nowhere when `out` is null.
    void string(std::string* out) {
        expect('"');
        while (true) {
            // A run of plain ASCII goes over in one append.
            const std::size_t run = at_;
            while (at_ < text_.size()) {
                const auto c = static_cast<unsigned char>(text_[at_]);
                if (c == '"' || c == '\\' || c < 0x20 || c >= 0x80) {
                    break;
                }
                ++at_;
            }
            if (out != nullptr && at_ > run) {
                out->append(text_.substr(run, at_ - run));
            }
            if (at_ >= text_.size()) {
                fail("an unterminated string");
            }
            const char c = text_[at_];
            if (c == '"') {
                ++at_;
                return;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                fail("a control character inside a string");
            }
            if (static_cast<unsigned char>(c) >= 0x80) {
                raw_character(out);
                continue;
            }
            ++at_;
            const char escape = peek();
            ++at_;
            const auto put = [out](char value) {
                if (out != nullptr) {
                    out->push_back(value);
                }
            };
            switch (escape) {
                case '"':
                case '\\':
                case '/':
                    put(escape);
                    break;
                case 'b':
                    put('\b');
                    break;
                case 'f':
                    put('\f');
                    break;
                case 'n':
                    put('\n');
                    break;
                case 'r':
                    put('\r');
                    break;
                case 't':
                    put('\t');
                    break;
                case 'u': {
                    char32_t code = hex4();
                    if (code >= 0xDC00 && code <= 0xDFFF) {
                        fail("a lone low surrogate");
                    }
                    if (code >= 0xD800 && code <= 0xDBFF) {
                        if (text_.substr(at_, 2) != "\\u") {
                            fail("a lone high surrogate");
                        }
                        at_ += 2;
                        const char32_t low = hex4();
                        if (low < 0xDC00 || low > 0xDFFF) {
                            fail("a high surrogate without its low surrogate");
                        }
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    }
                    if (out != nullptr) {
                        append_utf8(*out, code);
                    }
                    break;
                }
                default:
                    fail("an invalid escape");
            }
        }
    }

    void number(JsonValue* out) {
        const std::size_t start = at_;
        if (peek() == '-') {
            ++at_;
        }
        const auto digits = [&] {
            const std::size_t from = at_;
            while (at_ < text_.size() && text_[at_] >= '0' && text_[at_] <= '9') {
                ++at_;
            }
            return at_ - from;
        };
        if (peek() == '0') {
            ++at_;
        } else if (digits() == 0) {
            fail("an invalid value");
        }
        bool integral = true;
        if (peek() == '.') {
            ++at_;
            integral = false;
            if (digits() == 0) {
                fail("a number without digits after its point");
            }
        }
        if (peek() == 'e' || peek() == 'E') {
            ++at_;
            integral = false;
            if (peek() == '+' || peek() == '-') {
                ++at_;
            }
            if (digits() == 0) {
                fail("a number without exponent digits");
            }
        }
        if (out == nullptr) {
            return;
        }
        const std::string_view number = text_.substr(start, at_ - start);
        const char* begin = number.data();
        const char* end = std::to_address(number.end());
        const auto result = integral ? std::from_chars(begin, end, out->integer_)
                                     : std::from_chars(begin, end, out->real_);
        if (result.ec != std::errc() || result.ptr != end) {
            at_ = start;
            fail(integral ? "an integer outside 128 bits" : "a number outside double range");
        }
        out->kind_ = integral ? JsonValue::Kind::integer : JsonValue::Kind::real;
    }

    std::string_view text_;
    std::span<const std::vector<std::string_view>> skip_;
    std::size_t at_ = 0;
    std::vector<std::string> path_;  // member names from the root; "" for array items
};

JsonValue parse_json(std::span<const std::byte> document,
                     std::span<const std::vector<std::string_view>> skip) {
    return JsonParser(document, skip).parse();
}

}  // namespace kinomtl::text
