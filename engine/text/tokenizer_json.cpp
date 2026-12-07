// tokenizer.json through json.hpp, with JSON's types checked. Foundation's JSON parser
// cannot read it: it drops a leading U+FEFF from every string, and three pieces of Gemma 4's
// vocabulary start with one.
#include <limits>
#include <map>
#include <string>
#include <unordered_map>

#include "engine/text/tokenizer.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"

namespace kinomtl::text {

namespace {

using Kind = JsonValue::Kind;

constexpr Require require("tokenizer JSON ");

// A JSON integer of at least 0; true and false are not integers.
bool is_non_negative_integer(const JsonValue* value) {
    return value != nullptr && value->is(Kind::integer) && value->integer() >= 0;
}

// Whether the post-processor's single-sequence template's first item is the special token <bos>.
bool prepends_bos(const JsonValue& document) {
    const JsonValue* processor = document.find("post_processor");
    if (processor == nullptr || !processor->is(Kind::object)) {
        return false;
    }
    const JsonValue* single = processor->find("single");
    if (single == nullptr || !single->is(Kind::array) || single->array().empty()) {
        return false;
    }
    const JsonValue* token = single->array().front().find("SpecialToken");
    if (token == nullptr || !token->is(Kind::object)) {
        return false;
    }
    const JsonValue* name = token->find("id");
    return name != nullptr && name->is(Kind::string) && name->string() == "<bos>";
}

}  // namespace

TokenizerJson parse_tokenizer_json(std::span<const std::byte> json) {
    // The merges are half a million entries that the derivation never reads.
    const std::vector<std::vector<std::string_view>> skip = {{"model", "merges"}};
    const JsonValue document = parse_json(json, skip);
    require(document.is(Kind::object), "root must be an object");
    const JsonValue* model = document.find("model");
    require(model != nullptr && model->is(Kind::object), "model must be an object");

    TokenizerJson out;
    const JsonValue* type = model->find("type");
    out.model_type = type != nullptr && type->is(Kind::string) ? type->string() : "";

    // The vocabulary: piece -> id, ids non-negative integers, unique and dense. A repeated name
    // keeps its last id.
    const JsonValue* vocab = model->find("vocab");
    require(vocab != nullptr && vocab->is(Kind::object), "model.vocab must be an object");
    std::unordered_map<std::string_view, const JsonValue*> pieces;
    pieces.reserve(vocab->members().size());
    for (const JsonValue::Member& member : vocab->members()) {
        pieces[member.first] = &member.second;
    }
    out.vocab.resize(pieces.size());
    std::vector<bool> seen(pieces.size(), false);
    for (const auto& [piece, index] : pieces) {
        require(is_non_negative_integer(index), "vocabulary ids must be non-negative integers");
        const auto at = static_cast<std::uint64_t>(index->integer());
        require(at < pieces.size(), "vocabulary ids must be dense");
        require(!seen[at], "repeats vocabulary id " + std::to_string(at));
        seen[at] = true;
        out.vocab[at] = std::string(piece);
    }

    // The added tokens: an array of {id, content, special}.
    if (const JsonValue* added = document.find("added_tokens")) {
        require(added->is(Kind::array), "added_tokens must be an array");
        std::map<std::int64_t, std::string> contents;
        for (const JsonValue& item : added->array()) {
            require(item.is(Kind::object), "added_tokens entry must be an object");
            const JsonValue* index = item.find("id");
            const JsonValue* content = item.find("content");
            const JsonValue* special = item.find("special");
            require(is_non_negative_integer(index) &&
                        index->integer() <= std::numeric_limits<std::int32_t>::max() &&
                        content != nullptr && content->is(Kind::string) &&
                        (special == nullptr || special->is(Kind::boolean)),
                    "added token ids/content/policy are invalid");
            TokenizerJson::AddedToken token{index->integer(), content->string(),
                                            special != nullptr && special->boolean()};
            const auto [earlier, first] = contents.emplace(token.id, token.content);
            require(first || earlier->second == token.content,
                    "repeats added token id " + std::to_string(token.id));
            out.added_tokens.push_back(std::move(token));
        }
    }

    // model.unk_token: <unk> where it is missing, null, false, 0 or empty; any other value must be
    // a string.
    const JsonValue* unknown = model->find("unk_token");
    if (unknown == nullptr || !unknown->truthy()) {
        out.unk_token = "<unk>";
    } else {
        require(unknown->is(Kind::string), "has no valid unknown token");
        out.unk_token = unknown->string();
    }
    const JsonValue* byte_fallback = model->find("byte_fallback");
    out.byte_fallback = byte_fallback == nullptr || byte_fallback->truthy();
    out.post_processor_prepends_bos = prepends_bos(document);
    return out;
}

}  // namespace kinomtl::text
