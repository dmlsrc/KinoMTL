// A port of Python 3.15's tomllib parser: CPython v3.15.0, Lib/tomllib/_parser.py and _re.py,
// Copyright (c) 2021 Taneli Hukkinen, MIT (THIRD_PARTY_LICENSES.md). Each function keeps the name
// and the order of checks of the tomllib function it ports, so the two read alike. The changes:
// C++ on the document's characters as a std::u32string, as tomllib indexes a str; _re.py's
// regular expressions written out as the matches Python's re makes; Python's datetime checks
// written out, and bytes.decode() as kinomtl/text/unicode.hpp's decode_utf8 reads it; integers in
// 128 bits and nesting bounded, where Python has no bound; and the refusals in TOML's terms,
// naming the key as TOML spells it, with a date, a time or a number that does not read refused as
// that rather than as the text left after it.
#include "kinomtl/text/toml.hpp"

#include <xlocale.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>

#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::text {

namespace {

using Text = std::u32string;
using Key = std::vector<Text>;
using Pos = std::size_t;
using Kind = TomlValue::Kind;

constexpr char32_t kEnd = 0xFFFFFFFF;  // past the document: never a character
// The most parts a key may have; a longer one is refused.
constexpr std::size_t kMaxKeyParts = 1000;
// The deepest arrays and inline tables may nest; a deeper document is refused.
constexpr int kMaxNesting = 256;

[[noreturn]] void kind_error(const char* wanted) {
    throw Error(std::string("TOML: the value is not ") + wanted);
}

std::string utf8(const Text& text) {
    std::string out;
    out.reserve(text.size());
    for (const char32_t c : text) {
        append_utf8(out, c);
    }
    return out;
}

Key concat(const Key& a, const Key& b) {
    Key out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

Key prefix(const Key& key, std::size_t count) { return Key(key.begin(), key.begin() + count); }

// A parsed value: a table, an array, a string, an integer, a float, a boolean, or a date and time.
// A table keeps its members in insertion order.
struct Node {
    Kind kind = Kind::table;
    bool boolean = false;
    __int128 integer = 0;
    double real = 0.0;
    Text string;
    TomlValue::DateTime datetime;
    std::vector<Node> array;
    std::vector<std::pair<Text, Node>> members;
    std::unordered_map<Text, std::size_t> index;

    bool is_table() const { return kind == Kind::table; }
    bool is_array() const { return kind == Kind::array; }

    Node* find(const Text& name) {
        const auto found = index.find(name);
        return found == index.end() ? nullptr : &members[found->second].second;
    }
    const Node* find(const Text& name) const {
        const auto found = index.find(name);
        return found == index.end() ? nullptr : &members[found->second].second;
    }
    Node& insert(const Text& name, Node value) {
        index.emplace(name, members.size());
        members.emplace_back(name, std::move(value));
        return members.back().second;
    }
};

Node table() { return Node{}; }

// A value's kind as a message names it.
std::string kind_text(const Node& node) {
    switch (node.kind) {
        case Kind::boolean:
            return "a boolean";
        case Kind::integer:
            return "an integer";
        case Kind::real:
            return "a float";
        case Kind::string:
            return "a string";
        case Kind::offset_datetime:
        case Kind::local_datetime:
            return "a date-time";
        case Kind::local_date:
            return "a date";
        case Kind::local_time:
            return "a time";
        case Kind::array:
            return "an array";
        case Kind::table:
            break;
    }
    return "a table";
}

// Marks on keys and namespaces: kFrozen for an inline array or table's namespace, kExplicitNest
// for a nest made explicitly, which "[table]" can no longer open.
class Flags {
   public:
    static constexpr std::uint8_t kFrozen = 1;
    static constexpr std::uint8_t kExplicitNest = 2;

    void add_pending(const Key& key, std::uint8_t flag) { pending_.emplace(key, flag); }

    void finalize_pending() {
        for (const auto& [key, flag] : pending_) {
            set(key, flag, false);
        }
        pending_.clear();
    }

    void unset_all(const Key& key) {
        std::map<Text, Entry>* cont = &root_;
        for (std::size_t i = 0; i + 1 < key.size(); ++i) {
            const auto found = cont->find(key[i]);
            if (found == cont->end()) {
                return;
            }
            cont = &found->second.nested;
        }
        cont->erase(key.back());
    }

    void set(const Key& key, std::uint8_t flag, bool recursive) {
        std::map<Text, Entry>* cont = &root_;
        for (std::size_t i = 0; i + 1 < key.size(); ++i) {
            cont = &(*cont)[key[i]].nested;
        }
        Entry& entry = (*cont)[key.back()];
        (recursive ? entry.recursive_flags : entry.flags) |= flag;
    }

    bool is(const Key& key, std::uint8_t flag) const {
        if (key.empty()) {
            return false;  // the document's root has no flags
        }
        const std::map<Text, Entry>* cont = &root_;
        for (std::size_t i = 0; i + 1 < key.size(); ++i) {
            const auto found = cont->find(key[i]);
            if (found == cont->end()) {
                return false;
            }
            if ((found->second.recursive_flags & flag) != 0) {
                return true;
            }
            cont = &found->second.nested;
        }
        const auto found = cont->find(key.back());
        return found != cont->end() &&
               ((found->second.flags | found->second.recursive_flags) & flag) != 0;
    }

   private:
    struct Entry {
        std::uint8_t flags = 0;
        std::uint8_t recursive_flags = 0;
        std::map<Text, Entry> nested;
    };
    std::map<Text, Entry> root_;
    std::set<std::pair<Key, std::uint8_t>> pending_;
};

// The document's root table as the parser builds it. Where a key reaches a value that is not a
// table, get_or_create_nest() fails with nullptr and append_nest_to_list() with false.
class NestedDict {
   public:
    Node dict = table();

    Node* get_or_create_nest(const Key& key, bool access_lists = true) {
        Node* cont = &dict;
        for (const Text& k : key) {
            Node* next = cont->find(k);
            if (next == nullptr) {
                next = &cont->insert(k, table());
            }
            cont = next;
            if (access_lists && cont->is_array()) {
                cont = &cont->array.back();
            }
            if (!cont->is_table()) {
                return nullptr;
            }
        }
        return cont;
    }

    // The value at `key`, creating none, an array of tables read at its last table; nullptr where
    // there is none.
    const Node* at(const Key& key) const {
        const Node* cont = &dict;
        for (const Text& k : key) {
            if (cont->is_array() && !cont->array.empty()) {
                cont = &cont->array.back();
            }
            cont = cont->is_table() ? cont->find(k) : nullptr;
            if (cont == nullptr) {
                return nullptr;
            }
        }
        return cont;
    }

    // The first of `key`'s prefixes that holds a value other than a table, walked as
    // get_or_create_nest() walks it: its length and value; a length of 0 when there is none.
    std::pair<std::size_t, const Node*> first_value(const Key& key, bool access_lists) const {
        const Node* cont = &dict;
        for (std::size_t i = 0; i < key.size(); ++i) {
            cont = cont->find(key[i]);
            if (cont == nullptr) {
                return {0, nullptr};
            }
            if (access_lists && cont->is_array() && !cont->array.empty() &&
                cont->array.back().is_table()) {
                cont = &cont->array.back();
            }
            if (!cont->is_table()) {
                return {i + 1, cont};
            }
        }
        return {0, nullptr};
    }

    bool append_nest_to_list(const Key& key) {
        Node* cont = get_or_create_nest(prefix(key, key.size() - 1));
        if (cont == nullptr) {
            return false;
        }
        Node* list = cont->find(key.back());
        if (list != nullptr) {
            if (!list->is_array()) {
                return false;
            }
            list->array.push_back(table());
        } else {
            Node fresh;
            fresh.kind = Kind::array;
            fresh.array.push_back(table());
            cont->insert(key.back(), std::move(fresh));
        }
        return true;
    }
};

bool in_ascii_ctrl(char32_t c) { return c < 0x20 || c == 0x7F; }

// The characters a comment or a string may not hold: controls but the tab, and, in multi-line
// strings, but the newline too.
bool illegal_basic(char32_t c) { return in_ascii_ctrl(c) && c != U'\t'; }
bool illegal_multiline(char32_t c) { return in_ascii_ctrl(c) && c != U'\t' && c != U'\n'; }

bool toml_ws(char32_t c) { return c == U' ' || c == U'\t'; }
bool toml_ws_and_newline(char32_t c) { return toml_ws(c) || c == U'\n'; }
bool bare_key_char(char32_t c) {
    return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z') || (c >= U'0' && c <= U'9') ||
           c == U'-' || c == U'_';
}
bool key_initial_char(char32_t c) { return bare_key_char(c) || c == U'"' || c == U'\''; }

// A key as TOML spells it: its parts between dots, each bare where it may be and quoted where not.
std::string key_text(const Key& key) {
    std::string out;
    for (const Text& part : key) {
        const bool bare = !part.empty() && std::all_of(part.begin(), part.end(), bare_key_char);
        out += (out.empty() ? "" : ".") + (bare ? utf8(part) : quoted(utf8(part)));
    }
    return out;
}

// A character a document may not hold where it stands: a line break by name, any other control by
// its code point.
std::string character_text(char32_t c) {
    if (c == U'\n') {
        return "a line break";
    }
    return std::format("the control character U+{:04X}", static_cast<unsigned>(c));
}

bool hexdigit(char32_t c) {
    return (c >= U'0' && c <= U'9') || (c >= U'a' && c <= U'f') || (c >= U'A' && c <= U'F');
}
bool decimal(char32_t c) { return c >= U'0' && c <= U'9'; }
bool octal(char32_t c) { return c >= U'0' && c <= U'7'; }
bool binary(char32_t c) { return c == U'0' || c == U'1'; }

int hex_value(char32_t c) {
    if (c >= U'0' && c <= U'9') {
        return static_cast<int>(c - U'0');
    }
    if (c >= U'a' && c <= U'f') {
        return static_cast<int>(c - U'a' + 10);
    }
    return static_cast<int>(c - U'A' + 10);
}

bool is_unicode_scalar_value(std::uint32_t codepoint) {
    return codepoint <= 55295 || (codepoint >= 57344 && codepoint <= 1114111);
}

bool leap(int year) { return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0); }

int days_in_month(int year, int month) {
    static constexpr std::array days = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return month == 2 && leap(year) ? 29 : days[month - 1];
}

class Parser {
   public:
    explicit Parser(Text src) : src_(std::move(src)) {}

    // The whole document, once "\r\n" has become "\n", as its root table.
    Node loads() {
        Pos pos = 0;
        Key header;
        // Parse one statement at a time (typically one line of the source).
        while (true) {
            // 1. Skip the line's leading whitespace.
            pos = skip_chars(pos, toml_ws);
            // 2. Expect the end of the document, the end of the line, a comment, a key/value
            //    pair, a table or an array of tables; skip trailing whitespace where it applies.
            char32_t c = at(pos);
            if (c == kEnd) {
                break;
            }
            if (c == U'\n') {
                pos += 1;
                continue;
            }
            if (key_initial_char(c)) {
                pos = key_value_rule(pos, header);
                pos = skip_chars(pos, toml_ws);
            } else if (c == U'[') {
                const char32_t second = at(pos + 1);
                flags_.finalize_pending();
                if (second == U'[') {
                    pos = create_list_rule(pos, header);
                } else {
                    pos = create_dict_rule(pos, header);
                }
                pos = skip_chars(pos, toml_ws);
            } else if (c == U'\uFEFF' && pos == 0) {
                fail("the document begins with a byte order mark, which TOML does not take", pos);
            } else if (c != U'#') {
                fail("expected a key, a table header or a comment", pos);
            }
            // 3. Skip a comment.
            pos = skip_comment(pos);
            // 4. Expect the end of the line or of the document.
            c = at(pos);
            if (c == kEnd) {
                break;
            }
            if (c != U'\n') {
                fail("expected the end of the line", pos);
            }
            pos += 1;
        }
        return std::move(out_.dict);
    }

   private:
    Text src_;
    NestedDict out_;
    Flags flags_;
    int depth_ = 0;

    char32_t at(Pos pos) const { return pos < src_.size() ? src_[pos] : kEnd; }

    bool startswith(Pos pos, std::u32string_view text) const {
        return pos <= src_.size() && std::u32string_view(src_).substr(pos).starts_with(text);
    }

    // The document refused at `pos`: the reason, and its line and column or the document's end.
    [[noreturn]] void fail(const std::string& message, Pos pos) const {
        const Pos end = std::min(pos, src_.size());
        std::size_t line = 1;
        Pos last_newline = Text::npos;
        for (Pos i = 0; i < end; ++i) {
            if (src_[i] == U'\n') {
                ++line;
                last_newline = i;
            }
        }
        const std::size_t column = line == 1 ? pos + 1 : pos - last_newline;
        throw TomlError(message, line, column, pos >= src_.size());
    }

    template <class Set>
    Pos skip_chars(Pos pos, Set chars) const {
        while (pos < src_.size() && chars(src_[pos])) {
            ++pos;
        }
        return pos;
    }

    // To `expect` through a comment or a literal string, `what`: a string not closed is refused,
    // and so is a character `error_on` takes.
    template <class Set>
    Pos skip_until(Pos pos, std::u32string_view expect, Set error_on, bool error_on_eof,
                   const char* what) const {
        Pos new_pos = src_.find(expect, pos);
        if (new_pos == Text::npos) {
            new_pos = src_.size();
            if (error_on_eof) {
                fail(std::string("the string is not closed with ") +
                         (expect.size() == 1 ? "an apostrophe" : "three apostrophes"),
                     new_pos);
            }
        }
        for (Pos i = pos; i < new_pos; ++i) {
            if (error_on(src_[i])) {
                illegal(src_[i], what, i);
            }
        }
        return new_pos;
    }

    // A character a comment or a string may not hold: a line break, which ends a one-line
    // string before it is closed, or a control.
    [[noreturn]] void illegal(char32_t c, const char* what, Pos pos) const {
        if (c == U'\n' && std::string_view(what) == "string") {
            fail("the string is not closed on its line", pos);
        }
        fail(std::string("a ") + what + " cannot hold " + character_text(c), pos);
    }

    // A key that reaches into an inline table or array, which no later header or key may extend:
    // the first such part of `key` in `dict`, which `flags` marks.
    [[noreturn]] void frozen(const Flags& flags, const NestedDict& dict, const Key& key,
                             Pos pos) const {
        std::size_t length = 1;
        while (length < key.size() && !flags.is(prefix(key, length), Flags::kFrozen)) {
            ++length;
        }
        const Key part = prefix(key, length);
        const Node* node = dict.at(part);
        fail(key_text(part) +
                 (node != nullptr && node->is_array() ? " is an array" : " is an inline table") +
                 " and cannot be extended",
             pos);
    }

    // A key whose path in `dict` holds a value where a table must be.
    [[noreturn]] void not_a_table(const NestedDict& dict, const Key& key, Pos pos,
                                  bool access_lists = true) const {
        const auto [length, node] = dict.first_value(key, access_lists);
        if (length == 0) {
            fail(key_text(key) + " is not a table", pos);
        }
        fail(key_text(prefix(key, length)) + " is " + kind_text(*node) + ", not a table", pos);
    }

    Pos skip_comment(Pos pos) const {
        if (at(pos) == U'#') {
            return skip_until(pos + 1, U"\n", illegal_basic, false, "comment");
        }
        return pos;
    }

    Pos skip_comments_and_array_ws(Pos pos) const {
        while (true) {
            const Pos before = pos;
            pos = skip_chars(pos, toml_ws_and_newline);
            pos = skip_comment(pos);
            if (pos == before) {
                return pos;
            }
        }
    }

    // A refusal of the header's key points at the header.
    Pos create_dict_rule(Pos pos, Key& header) {
        const Pos start = pos;
        pos += 1;  // skip "["
        pos = skip_chars(pos, toml_ws);
        Key key;
        pos = parse_key(pos, key);
        if (flags_.is(key, Flags::kFrozen)) {
            frozen(flags_, out_, key, start);
        }
        if (flags_.is(key, Flags::kExplicitNest)) {
            fail(key_text(key) + " is defined twice", start);
        }
        flags_.set(key, Flags::kExplicitNest, false);
        if (out_.get_or_create_nest(key) == nullptr) {
            not_a_table(out_, key, start);
        }
        if (!startswith(pos, U"]")) {
            fail("expected ] to close the table header", pos);
        }
        header = std::move(key);
        return pos + 1;
    }

    // A refusal of the header's key points at the header.
    Pos create_list_rule(Pos pos, Key& header) {
        const Pos start = pos;
        pos += 2;  // skip "[["
        pos = skip_chars(pos, toml_ws);
        Key key;
        pos = parse_key(pos, key);
        if (flags_.is(key, Flags::kFrozen)) {
            frozen(flags_, out_, key, start);
        }
        // Free the namespace now that it points to another empty list item, but keep this key
        // itself from a table declaration.
        flags_.unset_all(key);
        flags_.set(key, Flags::kExplicitNest, false);
        if (!out_.append_nest_to_list(key)) {
            const Key parent = prefix(key, key.size() - 1);
            if (out_.first_value(parent, true).first != 0) {
                not_a_table(out_, parent, start);
            }
            fail(key_text(key) + " is " + kind_text(*out_.at(key)) + ", not an array of tables",
                 start);
        }
        if (!startswith(pos, U"]]")) {
            fail("expected ]] to close the array of tables header", pos);
        }
        header = std::move(key);
        return pos + 2;
    }

    // A refusal of the pair's key points at the key.
    Pos key_value_rule(Pos pos, const Key& header) {
        const Pos start = pos;
        Key key;
        Node value;
        pos = parse_key_value_pair(pos, key, value);
        const Key key_parent = prefix(key, key.size() - 1);
        const Text& key_stem = key.back();
        const Key abs_key_parent = concat(header, key_parent);

        for (std::size_t i = 1; i < key.size(); ++i) {
            const Key cont_key = concat(header, prefix(key, i));
            // Dotted key syntax must not redefine an existing table.
            if (flags_.is(cont_key, Flags::kExplicitNest)) {
                fail(key_text(cont_key) + " is already defined, and a dotted key cannot extend it",
                     start);
            }
            // The containers in the relative path cannot be opened with the table syntax or
            // dotted key/value syntax in later table sections.
            flags_.add_pending(cont_key, Flags::kExplicitNest);
        }
        if (flags_.is(abs_key_parent, Flags::kFrozen)) {
            frozen(flags_, out_, abs_key_parent, start);
        }
        Node* nest = out_.get_or_create_nest(abs_key_parent);
        if (nest == nullptr) {
            not_a_table(out_, abs_key_parent, start);
        }
        if (nest->find(key_stem) != nullptr) {
            fail(key_text(concat(header, key)) + " is defined twice", start);
        }
        // Inline tables' and arrays' namespaces are immutable, recursively.
        if (value.is_table() || value.is_array()) {
            flags_.set(concat(header, key), Flags::kFrozen, true);
        }
        nest->insert(key_stem, std::move(value));
        return pos;
    }

    Pos parse_key_value_pair(Pos pos, Key& key, Node& value) {
        pos = parse_key(pos, key);
        if (at(pos) != U'=') {
            fail("expected = after the key", pos);
        }
        pos += 1;
        pos = skip_chars(pos, toml_ws);
        return parse_value(pos, value);
    }

    Pos parse_key(Pos pos, Key& key) {
        Text part;
        pos = parse_key_part(pos, part);
        key.assign(1, std::move(part));
        pos = skip_chars(pos, toml_ws);
        while (true) {
            if (at(pos) != U'.') {
                return pos;
            }
            pos += 1;
            pos = skip_chars(pos, toml_ws);
            pos = parse_key_part(pos, part);
            key.push_back(std::move(part));
            if (key.size() > kMaxKeyParts) {
                fail("a key has more than " + std::to_string(kMaxKeyParts) + " parts", pos);
            }
            pos = skip_chars(pos, toml_ws);
        }
    }

    Pos parse_key_part(Pos pos, Text& part) {
        const char32_t c = at(pos);
        if (c != kEnd && bare_key_char(c)) {
            const Pos start = pos;
            pos = skip_chars(pos, bare_key_char);
            part = src_.substr(start, pos - start);
            return pos;
        }
        if (c == U'\'') {
            return parse_literal_str(pos, part);
        }
        if (c == U'"') {
            return parse_one_line_basic_str(pos, part);
        }
        fail("expected a key", pos);
    }

    Pos parse_one_line_basic_str(Pos pos, Text& out) {
        pos += 1;
        return parse_basic_str(pos, false, out);
    }

    // Arrays and inline tables nest at most kMaxNesting deep.
    void enter(Pos pos) {
        if (++depth_ > kMaxNesting) {
            fail("arrays and inline tables nest more than " + std::to_string(kMaxNesting) + " deep",
                 pos);
        }
    }

    Pos parse_array(Pos pos, Node& array) {
        enter(pos);
        pos += 1;
        array.kind = Kind::array;
        pos = skip_comments_and_array_ws(pos);
        if (startswith(pos, U"]")) {
            --depth_;
            return pos + 1;
        }
        while (true) {
            Node value;
            pos = parse_value(pos, value);
            array.array.push_back(std::move(value));
            pos = skip_comments_and_array_ws(pos);
            const char32_t c = at(pos);
            if (c == U']') {
                --depth_;
                return pos + 1;
            }
            if (c != U',') {
                fail("expected , or ] after the array's value", pos);
            }
            pos += 1;
            pos = skip_comments_and_array_ws(pos);
            if (startswith(pos, U"]")) {
                --depth_;
                return pos + 1;
            }
        }
    }

    Pos parse_inline_table(Pos pos, Node& result) {
        enter(pos);
        pos += 1;
        NestedDict nested_dict;
        Flags flags;
        pos = skip_comments_and_array_ws(pos);
        if (startswith(pos, U"}")) {
            --depth_;
            result = std::move(nested_dict.dict);
            return pos + 1;
        }
        while (true) {
            const Pos start = pos;  // where a refusal of the pair's key points
            Key key;
            Node value;
            pos = parse_key_value_pair(pos, key, value);
            const Key key_parent = prefix(key, key.size() - 1);
            const Text& key_stem = key.back();
            if (flags.is(key, Flags::kFrozen)) {
                frozen(flags, nested_dict, key, start);
            }
            Node* nest = nested_dict.get_or_create_nest(key_parent, false);
            if (nest == nullptr) {
                not_a_table(nested_dict, key_parent, start, false);
            }
            if (nest->find(key_stem) != nullptr) {
                fail(key_text(key) + " is defined twice", start);
            }
            const bool container = value.is_table() || value.is_array();
            nest->insert(key_stem, std::move(value));
            pos = skip_comments_and_array_ws(pos);
            const char32_t c = at(pos);
            if (c == U'}') {
                --depth_;
                result = std::move(nested_dict.dict);
                return pos + 1;
            }
            if (c != U',') {
                fail("expected , or } after the inline table's value", pos);
            }
            pos += 1;
            pos = skip_comments_and_array_ws(pos);
            if (startswith(pos, U"}")) {
                --depth_;
                result = std::move(nested_dict.dict);
                return pos + 1;
            }
            if (container) {
                flags.set(key, Flags::kFrozen, true);
            }
        }
    }

    Pos parse_basic_str_escape(Pos pos, bool multiline, Text& out) {
        const Pos start = pos;
        const Text escape_id = src_.substr(pos, 2);
        pos += 2;
        if (multiline && (escape_id == U"\\ " || escape_id == U"\\\t" || escape_id == U"\\\n")) {
            // Skip whitespace to the next character that is not, or to the end of the document;
            // anything but a newline before it is an error.
            if (escape_id != U"\\\n") {
                pos = skip_chars(pos, toml_ws);
                const char32_t c = at(pos);
                if (c == kEnd) {
                    return pos;
                }
                if (c != U'\n') {
                    fail("only spaces may follow a backslash that ends a line", pos);
                }
                pos += 1;
            }
            return skip_chars(pos, toml_ws_and_newline);
        }
        if (escape_id == U"\\x") {
            return parse_hex_char(pos, 'x', 2, out);
        }
        if (escape_id == U"\\u") {
            return parse_hex_char(pos, 'u', 4, out);
        }
        if (escape_id == U"\\U") {
            return parse_hex_char(pos, 'U', 8, out);
        }
        static const std::map<Text, char32_t> replacements = {
            {U"\\b", U'\u0008'}, {U"\\t", U'\u0009'}, {U"\\n", U'\u000a'}, {U"\\f", U'\u000c'},
            {U"\\r", U'\u000d'}, {U"\\e", U'\u001b'}, {U"\\\"", U'"'},     {U"\\\\", U'\\'},
        };
        const auto found = replacements.find(escape_id);
        if (found == replacements.end()) {
            // The escape as written when its character is printable ASCII, else a backslash.
            const char32_t c = escape_id.size() == 2 ? escape_id[1] : kEnd;
            const std::string escape = c > U' ' && c < 0x7F ? utf8(escape_id) + " is not an escape"
                                                            : "a backslash must begin an escape";
            fail(escape +
                     "; TOML takes \\b, \\t, \\n, \\f, \\r, \\e, \\\", \\\\, \\xHH, \\uHHHH and "
                     "\\UHHHHHHHH",
                 start);
        }
        out.push_back(found->second);
        return pos;
    }

    // A hexadecimal escape's `hex_len` digits, `letter` its letter: x, u or U.
    Pos parse_hex_char(Pos pos, char letter, std::size_t hex_len, Text& out) {
        const Pos escape = pos - 2;  // its backslash, where a refusal points
        const Text hex_str = src_.substr(std::min(pos, src_.size()), hex_len);
        bool valid = hex_str.size() == hex_len;
        std::uint32_t hex_int = 0;
        for (const char32_t c : hex_str) {
            valid = valid && hexdigit(c);
            hex_int = valid ? (hex_int << 4) | static_cast<std::uint32_t>(hex_value(c)) : 0;
        }
        if (!valid) {
            fail(std::string(1, '\\') + letter + " takes " + std::to_string(hex_len) +
                     " hexadecimal digits",
                 escape);
        }
        pos += hex_len;
        if (!is_unicode_scalar_value(hex_int)) {
            fail(std::string(1, '\\') + letter + utf8(hex_str) + " is not a Unicode scalar value",
                 escape);
        }
        out.push_back(hex_int);
        return pos;
    }

    Pos parse_literal_str(Pos pos, Text& out) {
        pos += 1;  // skip the opening apostrophe
        const Pos start_pos = pos;
        pos = skip_until(pos, U"'", illegal_basic, true, "string");
        out = src_.substr(start_pos, pos - start_pos);
        return pos + 1;  // skip the closing apostrophe
    }

    Pos parse_multiline_str(Pos pos, bool literal, Text& result) {
        pos += 3;
        if (startswith(pos, U"\n")) {
            pos += 1;
        }
        char32_t delim = 0;
        if (literal) {
            delim = U'\'';
            const Pos end_pos = skip_until(pos, U"'''", illegal_multiline, true, "string");
            result = src_.substr(pos, end_pos - pos);
            pos = end_pos + 3;
        } else {
            delim = U'"';
            pos = parse_basic_str(pos, true, result);
        }
        // An end sequence 4 or 5 long instead of 3 adds one or two delimiters.
        if (at(pos) != delim) {
            return pos;
        }
        pos += 1;
        result.push_back(delim);
        if (at(pos) != delim) {
            return pos;
        }
        pos += 1;
        result.push_back(delim);
        return pos;
    }

    Pos parse_basic_str(Pos pos, bool multiline, Text& result) {
        const auto error_on = multiline ? illegal_multiline : illegal_basic;
        result.clear();
        Pos start_pos = pos;
        while (true) {
            const char32_t c = at(pos);
            if (c == kEnd) {
                fail("the string is not closed", pos);
            }
            if (c == U'"') {
                if (!multiline) {
                    result.append(src_, start_pos, pos - start_pos);
                    return pos + 1;
                }
                if (startswith(pos, U"\"\"\"")) {
                    result.append(src_, start_pos, pos - start_pos);
                    return pos + 3;
                }
                pos += 1;
                continue;
            }
            if (c == U'\\') {
                result.append(src_, start_pos, pos - start_pos);
                pos = parse_basic_str_escape(pos, multiline, result);
                start_pos = pos;
                continue;
            }
            if (error_on(c)) {
                illegal(c, "string", pos);
            }
            pos += 1;
        }
    }

    Pos parse_value(Pos pos, Node& value) {
        const char32_t c = at(pos);
        // Basic strings.
        if (c == U'"') {
            value.kind = Kind::string;
            if (startswith(pos, U"\"\"\"")) {
                return parse_multiline_str(pos, false, value.string);
            }
            return parse_one_line_basic_str(pos, value.string);
        }
        // Literal strings.
        if (c == U'\'') {
            value.kind = Kind::string;
            if (startswith(pos, U"'''")) {
                return parse_multiline_str(pos, true, value.string);
            }
            return parse_literal_str(pos, value.string);
        }
        // Booleans.
        if (c == U't' && startswith(pos, U"true")) {
            value.kind = Kind::boolean;
            value.boolean = true;
            return pos + 4;
        }
        if (c == U'f' && startswith(pos, U"false")) {
            value.kind = Kind::boolean;
            value.boolean = false;
            return pos + 5;
        }
        // Arrays.
        if (c == U'[') {
            return parse_array(pos, value);
        }
        // Inline tables.
        if (c == U'{') {
            return parse_inline_table(pos, value);
        }
        // Dates and times; text shaped as one that does not read as one is refused as that, which
        // the document could not hold anyway.
        if (const std::optional<Pos> end = match_datetime(pos, value)) {
            return *end;
        }
        if (const Pos end = shape_end(pos, U"dddd-dd-dd"); end != pos) {
            fail(utf8(src_.substr(pos, end - pos)) + " is not a date", pos);
        }
        if (const std::optional<Pos> end = match_localtime(pos, value)) {
            return *end;
        }
        if (const Pos end = time_shape_end(pos); end != pos) {
            fail(utf8(src_.substr(pos, end - pos)) + " is not a time", pos);
        }
        // Integers and ordinary floats. The pattern takes any value that starts with a digit, so
        // it comes after dates and times. A number followed by more of a number's characters,
        // which no value may be, is refused whole: 01, 1__0, 1., 0x.
        if (const std::optional<Pos> end = match_number(pos, value)) {
            if (number_char(at(*end))) {
                Pos token = *end;
                while (number_char(at(token))) {
                    ++token;
                }
                fail(utf8(src_.substr(pos, token - pos)) + " is not a number", pos);
            }
            return *end;
        }
        // Special floats.
        for (const std::u32string_view special :
             {U"inf", U"nan", U"+inf", U"-inf", U"+nan", U"-nan"}) {
            if (startswith(pos, special)) {
                value.kind = Kind::real;
                const bool negative = special.front() == U'-';
                const double magnitude = special.ends_with(U"inf")
                                             ? std::numeric_limits<double>::infinity()
                                             : std::numeric_limits<double>::quiet_NaN();
                value.real = negative ? -magnitude : magnitude;
                return pos + special.size();
            }
        }
        const bool letter = (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
        fail(letter ? "expected a value; a string takes quotes" : "expected a value", pos);
    }

    // Characters a number may hold, which no value may be followed by.
    static bool number_char(char32_t c) { return bare_key_char(c) || c == U'.' || c == U'+'; }

    // The end of `shape` at `pos`, 'd' a digit and any other character itself; `pos` when the
    // text there does not have it.
    Pos shape_end(Pos pos, std::u32string_view shape) const {
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] == U'd' ? digit(pos + i) < 0 : at(pos + i) != shape[i]) {
                return pos;
            }
        }
        return pos + shape.size();
    }

    // The end of a time's shape at `pos`, its hours and minutes, then its seconds; `pos` when the
    // text there has none.
    Pos time_shape_end(Pos pos) const {
        const Pos end = shape_end(pos, U"dd:dd");
        return end == pos ? pos : std::max(end, shape_end(end, U":dd"));
    }

    // A time read to `end` whose shape runs further, its seconds out of range, refused as a time.
    void refuse_partial_time(Pos pos, Pos end) const {
        const Pos shape = time_shape_end(pos);
        if (shape > end) {
            fail(utf8(src_.substr(pos, shape - pos)) + " is not a time", pos);
        }
    }

    int digit(Pos pos) const {
        const char32_t c = at(pos);
        return decimal(c) ? static_cast<int>(c - U'0') : -1;
    }

    // A time at `pos`:
    //   ([01][0-9]|2[0-3]):([0-5][0-9])(?::([0-5][0-9])(?:\.([0-9]{1,6})[0-9]*)?)?
    std::optional<Pos> match_time(Pos pos, TomlValue::DateTime& t) const {
        const int h1 = digit(pos), h2 = digit(pos + 1);
        if (h1 < 0 || h2 < 0 || !(h1 <= 1 || (h1 == 2 && h2 <= 3)) || at(pos + 2) != U':') {
            return std::nullopt;
        }
        const int m1 = digit(pos + 3), m2 = digit(pos + 4);
        if (m1 < 0 || m1 > 5 || m2 < 0) {
            return std::nullopt;
        }
        t.hour = h1 * 10 + h2;
        t.minute = m1 * 10 + m2;
        t.second = 0;
        t.microsecond = 0;
        Pos end = pos + 5;
        const int s1 = digit(end + 1), s2 = digit(end + 2);
        if (at(end) == U':' && s1 >= 0 && s1 <= 5 && s2 >= 0) {
            t.second = s1 * 10 + s2;
            end += 3;
            if (at(end) == U'.' && digit(end + 1) >= 0) {
                int micro = 0, kept = 0;
                for (end += 1; digit(end) >= 0; ++end) {
                    if (kept < 6) {
                        micro = micro * 10 + digit(end);
                        ++kept;
                    }
                }
                for (; kept < 6; ++kept) {
                    micro *= 10;
                }
                t.microsecond = micro;
            }
        }
        return end;
    }

    // A date at `pos`, then optionally [Tt ], a time and an offset ([Zz] or [+-]HH:MM).
    std::optional<Pos> match_datetime(Pos pos, Node& value) const {
        for (Pos i = 0; i < 4; ++i) {
            if (digit(pos + i) < 0) {
                return std::nullopt;
            }
        }
        const int mo1 = digit(pos + 5), mo2 = digit(pos + 6);
        const int d1 = digit(pos + 8), d2 = digit(pos + 9);
        const bool month = (mo1 == 0 && mo2 >= 1) || (mo1 == 1 && mo2 >= 0 && mo2 <= 2);
        const bool day = (d1 == 0 && d2 >= 1) || ((d1 == 1 || d1 == 2) && d2 >= 0) ||
                         (d1 == 3 && d2 >= 0 && d2 <= 1);
        if (at(pos + 4) != U'-' || at(pos + 7) != U'-' || !month || !day) {
            return std::nullopt;
        }
        TomlValue::DateTime t;
        t.year = digit(pos) * 1000 + digit(pos + 1) * 100 + digit(pos + 2) * 10 + digit(pos + 3);
        t.month = mo1 * 10 + mo2;
        t.day = d1 * 10 + d2;
        // A year from 1 to 9999, and a day its month has.
        if (t.year < 1 || t.day > days_in_month(t.year, t.month)) {
            fail(utf8(src_.substr(pos, 10)) + " is not a date", pos);
        }
        Pos end = pos + 10;
        Kind kind = Kind::local_date;
        const char32_t separator = at(end);
        if (separator == U'T' || separator == U't' || separator == U' ') {
            const Pos time = end + 1;
            const std::optional<Pos> time_end = match_time(time, t);
            if (!time_end && time_shape_end(time) != time) {
                fail(utf8(src_.substr(time, time_shape_end(time) - time)) + " is not a time", time);
            }
            if (time_end) {
                refuse_partial_time(time, *time_end);
                end = *time_end;
                kind = Kind::local_datetime;
                const char32_t sign = at(end);
                const int oh1 = digit(end + 1), oh2 = digit(end + 2);
                const int om1 = digit(end + 4), om2 = digit(end + 5);
                if (sign == U'Z' || sign == U'z') {
                    kind = Kind::offset_datetime;
                    t.offset_minutes = 0;
                    end += 1;
                } else if ((sign == U'+' || sign == U'-') && oh1 >= 0 && oh2 >= 0 &&
                           (oh1 <= 1 || (oh1 == 2 && oh2 <= 3)) && at(end + 3) == U':' &&
                           om1 >= 0 && om1 <= 5 && om2 >= 0) {
                    kind = Kind::offset_datetime;
                    const int minutes = (oh1 * 10 + oh2) * 60 + om1 * 10 + om2;
                    t.offset_minutes = sign == U'-' ? -minutes : minutes;
                    end += 6;
                } else if ((sign == U'+' || sign == U'-') &&
                           shape_end(end + 1, U"dd:dd") != end + 1) {
                    fail(utf8(src_.substr(end, 6)) + " is not an offset from UTC", end);
                }
            }
        }
        value.kind = kind;
        value.datetime = t;
        return end;
    }

    std::optional<Pos> match_localtime(Pos pos, Node& value) const {
        TomlValue::DateTime t;
        const std::optional<Pos> end = match_time(pos, t);
        if (end) {
            refuse_partial_time(pos, *end);
            value.kind = Kind::local_time;
            value.datetime = t;
        }
        return end;
    }

    // D(?:_?D)* from `pos` for the digits `is_digit` takes: its end, or nothing.
    template <class Digits>
    std::optional<Pos> digit_run(Pos pos, Digits is_digit) const {
        if (!is_digit(at(pos))) {
            return std::nullopt;
        }
        for (pos += 1;;) {
            if (is_digit(at(pos))) {
                pos += 1;
            } else if (at(pos) == U'_' && is_digit(at(pos + 1))) {
                pos += 2;
            } else {
                return pos;
            }
        }
    }

    // An integer's digits in `base`, its underscores skipped, into 128 bits.
    __int128 integer(Pos first, Pos end, int base, bool negative, Pos value_pos) const {
        constexpr unsigned __int128 limit = static_cast<unsigned __int128>(1) << 127;
        unsigned __int128 magnitude = 0;
        for (Pos i = first; i < end; ++i) {
            if (src_[i] == U'_') {
                continue;
            }
            const auto d = static_cast<unsigned>(hex_value(src_[i]));
            if (magnitude > (limit - d) / static_cast<unsigned>(base)) {
                fail("the integer does not fit in 128 bits", value_pos);
            }
            magnitude = magnitude * static_cast<unsigned>(base) + d;
        }
        if (magnitude == limit && !negative) {
            fail("the integer does not fit in 128 bits", value_pos);
        }
        return negative ? -static_cast<__int128>(magnitude - 1) - 1
                        : static_cast<__int128>(magnitude);
    }

    // A number at `pos`:
    //   0(?:x[0-9A-Fa-f](?:_?[0-9A-Fa-f])*|b[01](?:_?[01])*|o[0-7](?:_?[0-7])*)
    //   |[+-]?(?:0|[1-9](?:_?[0-9])*)(?:\.[0-9](?:_?[0-9])*)?(?:[eE][+-]?[0-9](?:_?[0-9])*)?
    // a float when its fraction or exponent matched, else an integer.
    std::optional<Pos> match_number(Pos pos, Node& value) const {
        if (at(pos) == U'0') {
            const char32_t radix = at(pos + 1);
            const auto based = [&](auto is_digit, int base) -> std::optional<Pos> {
                const std::optional<Pos> end = digit_run(pos + 2, is_digit);
                if (end) {
                    value.kind = Kind::integer;
                    value.integer = integer(pos + 2, *end, base, false, pos);
                }
                return end;
            };
            std::optional<Pos> end;
            if (radix == U'x') {
                end = based(hexdigit, 16);
            } else if (radix == U'b') {
                end = based(binary, 2);
            } else if (radix == U'o') {
                end = based(octal, 8);
            }
            if (end) {
                return end;
            }
        }
        Pos i = pos;
        const bool negative = at(i) == U'-';
        if (at(i) == U'+' || at(i) == U'-') {
            i += 1;
        }
        const Pos digits = i;
        if (at(i) == U'0') {
            i += 1;
        } else if (at(i) >= U'1' && at(i) <= U'9') {
            i = *digit_run(i, decimal);
        } else {
            return std::nullopt;
        }
        const Pos whole_end = i;
        if (at(i) == U'.') {
            if (const std::optional<Pos> end = digit_run(i + 1, decimal)) {
                i = *end;
            }
        }
        if (at(i) == U'e' || at(i) == U'E') {
            Pos j = i + 1;
            if (at(j) == U'+' || at(j) == U'-') {
                j += 1;
            }
            if (const std::optional<Pos> end = digit_run(j, decimal)) {
                i = *end;
            }
        }
        if (i == whole_end) {
            value.kind = Kind::integer;
            value.integer = integer(digits, whole_end, 10, negative, pos);
            return i;
        }
        // The nearest double, correctly rounded, to infinity past the largest double and toward
        // zero below the smallest; strtod does the same in the C locale.
        std::string text;
        for (Pos k = pos; k < i; ++k) {
            if (src_[k] != U'_') {
                text.push_back(static_cast<char>(src_[k]));
            }
        }
        value.kind = Kind::real;
        value.real = strtod_l(text.c_str(), nullptr, LC_C_LOCALE);
        return i;
    }
};

}  // namespace

class TomlBuilder {
   public:
    static TomlValue build(Node& node) {
        TomlValue out;
        out.kind_ = node.kind;
        switch (node.kind) {
            case Kind::boolean:
                out.boolean_ = node.boolean;
                break;
            case Kind::integer:
                out.integer_ = node.integer;
                break;
            case Kind::real:
                out.real_ = node.real;
                break;
            case Kind::string:
                out.string_ = utf8(node.string);
                break;
            case Kind::offset_datetime:
            case Kind::local_datetime:
            case Kind::local_date:
            case Kind::local_time:
                out.datetime_ = node.datetime;
                break;
            case Kind::array:
                out.array_.reserve(node.array.size());
                for (Node& item : node.array) {
                    out.array_.push_back(build(item));
                }
                break;
            case Kind::table:
                out.members_.reserve(node.members.size());
                for (auto& [name, item] : node.members) {
                    out.members_.emplace_back(utf8(name), build(item));
                }
                break;
        }
        return out;
    }
};

bool TomlValue::boolean() const {
    if (kind_ != Kind::boolean) {
        kind_error("true or false");
    }
    return boolean_;
}

__int128 TomlValue::integer() const {
    if (kind_ != Kind::integer) {
        kind_error("an integer");
    }
    return integer_;
}

double TomlValue::real() const {
    if (kind_ != Kind::real) {
        kind_error("a float");
    }
    return real_;
}

const std::string& TomlValue::string() const {
    if (kind_ != Kind::string) {
        kind_error("a string");
    }
    return string_;
}

const TomlValue::DateTime& TomlValue::datetime() const {
    if (kind_ != Kind::offset_datetime && kind_ != Kind::local_datetime &&
        kind_ != Kind::local_date && kind_ != Kind::local_time) {
        kind_error("a date or time");
    }
    return datetime_;
}

const std::vector<TomlValue>& TomlValue::array() const {
    if (kind_ != Kind::array) {
        kind_error("an array");
    }
    return array_;
}

const std::vector<TomlValue::Member>& TomlValue::members() const {
    if (kind_ != Kind::table) {
        kind_error("a table");
    }
    return members_;
}

const TomlValue* TomlValue::find(std::string_view name) const {
    if (kind_ != Kind::table) {
        return nullptr;
    }
    for (const Member& member : members_) {
        if (member.first == name) {
            return &member.second;
        }
    }
    return nullptr;
}

TomlError::TomlError(std::string reason, std::size_t line, std::size_t column, bool at_end)
    : Error(reason + (at_end ? " (at the end of the document)"
                             : " (at line " + std::to_string(line) + ", column " +
                                   std::to_string(column) + ")")),
      reason_(std::move(reason)),
      line_(line),
      column_(column),
      at_end_(at_end) {}

TomlValue parse_toml(std::string_view document) {
    const Text decoded = decode_utf8(document);
    // "\r\n" replaced with "\n" first, even in strings, as the specification allows.
    Text src;
    src.reserve(decoded.size());
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        if (decoded[i] == U'\r' && i + 1 < decoded.size() && decoded[i + 1] == U'\n') {
            continue;
        }
        src.push_back(decoded[i]);
    }
    Node root = Parser(std::move(src)).loads();
    return TomlBuilder::build(root);
}

TomlValue parse_toml(std::span<const std::byte> document) {
    return parse_toml(
        std::string_view(reinterpret_cast<const char*>(document.data()), document.size()));
}

}  // namespace kinomtl::text
