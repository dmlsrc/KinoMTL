// The Gemma tokenizer (text/tokenizer.hpp over text/bpe.hpp) on a small tokenizer.json written
// here: the derivation's types, scores and policy, prompts whose ids test each rule of the merge
// and of the encoding, and the inputs the derivation and SentencePiece refuse.
//
// The expected ids come from a separate implementation of the same derivation on SentencePiece
// 0.2.2, for the same vocabulary and prompts, on 2026-10-24.
#include "engine/text/tokenizer.hpp"

#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/text/bpe.hpp"
#include "tests/engine/text/tokenizer_fixture.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl::text;

using kinomtl::test::kExtra;
using kinomtl::test::kSun;
using kinomtl::test::kTool;
using kinomtl::test::tokenizer_json;
using Variant = kinomtl::test::TokenizerVariant;

TokenizerDerivation derive(const Variant& variant) {
    const std::string json = tokenizer_json(variant);
    return derive_tokenizer(
        parse_tokenizer_json(std::as_bytes(std::span(json.data(), json.size()))));
}

std::string describe(const std::vector<int>& ids) {
    std::string out = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        out += (i ? ", " : "") + std::to_string(ids[i]);
    }
    return out + "]";
}

void check_derivation() {
    const TokenizerDerivation d = derive({});
    KINOMTL_EXPECT(d.pieces.size() == 286 && d.model_vocab_size == 285,
                   "the vocabulary and the appended token");
    KINOMTL_EXPECT(d.first_normal == 262 && d.last_normal == 281,
                   "the normal block is [262, 281], not [" + std::to_string(d.first_normal) + ", " +
                       std::to_string(d.last_normal) + "]");
    KINOMTL_EXPECT(d.pad_id == 0 && d.eos_id == 1 && d.bos_id == 2 && d.unk_id == 3,
                   "the special ids");
    KINOMTL_EXPECT(d.special_token_ids == std::vector<int>({0, 1, 2, 3, 4, kTool, kExtra}),
                   "the special token ids are " + describe(d.special_token_ids));
    KINOMTL_EXPECT(!d.prepends_bos, "the post-processor adds no BOS");
    KINOMTL_EXPECT(d.literal_tokens.size() == 1 && d.literal_tokens[0].first == "<unk>" &&
                       d.literal_tokens[0].second == 3,
                   "the unknown token, an added token, is the one literal");
    const auto type = [&](int id) { return d.pieces.at(static_cast<std::size_t>(id)).type; };
    const auto score = [&](int id) { return d.pieces.at(static_cast<std::size_t>(id)).score; };
    KINOMTL_EXPECT(type(3) == PieceType::unknown, "<unk> is the unknown piece");
    KINOMTL_EXPECT(type(6) == PieceType::byte && type(261) == PieceType::byte,
                   "<0x00> to <0xFF> are byte pieces");
    for (const int id : {0, 4, kTool, kExtra, 276, 277, 278, 279}) {
        KINOMTL_EXPECT(type(id) == PieceType::user_defined,
                       "piece " + std::to_string(id) +
                           ", an added token or a whitespace run, is user-defined");
    }
    KINOMTL_EXPECT(type(262) == PieceType::normal && score(262) == 0.0f && score(266) == -4.0f &&
                       score(280) == -18.0f,
                   "normal pieces in the block score -(id - 262)");
    KINOMTL_EXPECT(type(5) == PieceType::normal && score(5) == -291.0f && score(283) == -569.0f,
                   "normal pieces outside the block score -(286 + id)");
}

void check_encodings() {
    const GemmaTokenizer tokenizer(derive({}));
    struct Case {
        std::string prompt;
        std::size_t max_length;
        std::vector<int> ids;
        const char* rule;
    };
    const std::string sun_book = std::string(kSun) + "\xe6\x9c\xac";  // U+65E5 U+672C
    const std::vector<Case> cases = {
        {"abc", 1024, {2, 263, 266}, "the higher-scoring pair, bc, merges first"},
        {"aaa", 1024, {2, 269, 263}, "of equal pairs the leftmost merges first"},
        {"a a", 1024, {2, 263, 268}, "a space becomes U+2581 and merges as a symbol"},
        {"a  b", 1024, {2, 263, 278, 264}, "a whitespace run is one frozen symbol"},
        {"a\n\n\nb", 1024, {2, 263, 277, 276, 264}, "the longest user-defined piece matches"},
        {"\xc3\xa9", 1024, {2, 201, 175}, "a piece the model lacks falls back to its bytes"},
        {"12", 1024, {2, 270, 271}, "digits stay apart without a piece for both"},
        {"zzy", 1024, {2, 273, 275}, "a normal piece outside the block merges last"},
        {"<bos>a", 1024, {2, 263}, "a leading <bos> in the text is the BOS"},
        {"a<unk>b", 1024, {2, 263, 3, 264}, "the literal <unk> is matched by the wrapper"},
        {"\xe3\x80\x80 abc \n", 1024, {2, 263, 266}, "Unicode's whitespace is stripped"},
        {"<|tool>x<extra>", 1024, {2, kTool, 272, kExtra}, "added tokens match as pieces"},
        {sun_book, 1024, {2, 280, 236, 162, 178}, "multibyte characters, one known"},
        {"abc", 2, {2, 263}, "the ids are cut to max_length"},
        {"", 1024, {2}, "an empty prompt is the BOS alone"},
        {"x\ta", 1024, {2, 272, 279, 263}, "a user-defined piece never merges"},
        {"<bos>abc", 2, {2, 263}, "ids that start with the BOS are cut too"},
    };
    for (const Case& c : cases) {
        const std::vector<int> ids = tokenizer.encode(c.prompt, c.max_length);
        KINOMTL_EXPECT(ids == c.ids,
                       std::string(c.rule) + ": " + describe(ids) + ", not " + describe(c.ids));
    }

    // A post-processor that starts its template with <bos>, as Gemma 3's does, puts one first
    // even before a <bos> of the text's own.
    Variant prepending;
    prepending.prepend_bos = true;
    const GemmaTokenizer bos_first(derive(prepending));
    KINOMTL_EXPECT(bos_first.encode("abc") == std::vector<int>({2, 263, 266}),
                   "the post-processor's BOS");
    KINOMTL_EXPECT(bos_first.encode("<bos>a") == std::vector<int>({2, 2, 263}),
                   "the post-processor's BOS before the text's own");
    KINOMTL_EXPECT(bos_first.encode("abc", 2) == std::vector<int>({2, 263}),
                   "the post-processor's BOS, then the cut");
}

std::string describe(const std::vector<Token>& tokens) {
    std::string out = "[";
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        out += (i ? ", " : "") + std::to_string(tokens[i].id) + " [" +
               std::to_string(tokens[i].begin) + ", " + std::to_string(tokens[i].end) + ")";
    }
    return out + "]";
}

// Each id's bytes of the prompt as given: a piece its characters, a space with the piece of the
// U+2581 it became, a byte-fallback id its byte, a literal token its text, the BOS none.
void check_token_bytes() {
    const GemmaTokenizer tokenizer(derive({}));
    struct Case {
        std::string prompt;
        std::size_t max_length;
        std::vector<Token> tokens;
        const char* rule;
    };
    const std::string sun_book = std::string(kSun) + "\xe6\x9c\xac";
    const std::vector<Case> cases = {
        {"abc", 1024, {{2, 0, 0}, {263, 0, 1}, {266, 1, 3}}, "a merged piece holds its bytes"},
        {"a a", 1024, {{2, 0, 0}, {263, 0, 1}, {268, 1, 3}}, "a space is in its U+2581's piece"},
        {"  a a \n",
         1024,
         {{2, 0, 0}, {263, 2, 3}, {268, 3, 5}},
         "bytes count from the prompt as given, before its whitespace is stripped"},
        {"a  b", 1024, {{2, 0, 0}, {263, 0, 1}, {278, 1, 3}, {264, 3, 4}}, "a whitespace run"},
        {"\xc3\xa9", 1024, {{2, 0, 0}, {201, 0, 1}, {175, 1, 2}}, "a byte-fallback id its byte"},
        {"a<unk>b",
         1024,
         {{2, 0, 0}, {263, 0, 1}, {3, 1, 6}, {264, 6, 7}},
         "a literal token holds its text"},
        {sun_book,
         1024,
         {{2, 0, 0}, {280, 0, 3}, {236, 3, 4}, {162, 4, 5}, {178, 5, 6}},
         "a multibyte piece holds its character, its fallback each byte"},
        {"<bos>abc", 2, {{2, 0, 5}, {263, 5, 6}}, "a BOS of the text holds it; the cut"},
        {"", 1024, {{2, 0, 0}}, "the BOS alone"},
    };
    for (const Case& c : cases) {
        const std::vector<Token> tokens = tokenizer.encode_tokens(c.prompt, c.max_length);
        KINOMTL_EXPECT(tokens == c.tokens, std::string(c.rule) + ": " + describe(tokens) +
                                               ", not " + describe(c.tokens));
    }

    Variant prepending;
    prepending.prepend_bos = true;
    const GemmaTokenizer bos_first(derive(prepending));
    const std::vector<Token> both = bos_first.encode_tokens("<bos>a");
    KINOMTL_EXPECT(
        (both == std::vector<Token>{{2, 0, 0}, {2, 0, 5}, {263, 5, 6}}),
        "the post-processor's BOS holds nothing, the text's its text: " + describe(both));

    // Without byte fallback, a run of unknown pieces is one unknown id that holds the run.
    const BpeModel plain({{"<unk>", 0.0f, PieceType::unknown}, {"a", 0.0f, PieceType::normal}},
                         false);
    const std::vector<Token> run = plain.encode_tokens(
        "a\xc3\xa9\xc3\xa9"
        "a");
    KINOMTL_EXPECT((run == std::vector<Token>{{1, 0, 1}, {0, 1, 5}, {1, 5, 6}}),
                   "an unknown run's id holds the run: " + describe(run));
}

using kinomtl::test::expect_refused;

void check_refusals() {
    Variant unigram;
    unigram.model_type = "Unigram";
    expect_refused([&] { derive(unigram); }, "a model that is not BPE");
    Variant short_bytes;
    short_bytes.vocab[6 + 0x41] = "A";
    expect_refused([&] { derive(short_bytes); }, "a byte block of 255 pieces");
    Variant no_bos;
    no_bos.vocab[2] = "<s>";
    expect_refused([&] { derive(no_bos); }, "a vocabulary without <bos>");
    expect_refused(
        [] {
            const std::string json =
                "{\"model\": {\"type\": \"BPE\", \"vocab\": {\"a\": 0, \"b\": 2}}}";
            parse_tokenizer_json(std::as_bytes(std::span(json.data(), json.size())));
        },
        "vocabulary ids with a gap");
    expect_refused(
        [] {
            BpeModel model({{"a", 0.0f, PieceType::normal},
                            {"a", 0.0f, PieceType::normal},
                            {"<unk>", 0.0f, PieceType::unknown}},
                           false);
        },
        "a piece defined twice");
    const GemmaTokenizer tokenizer(derive({}));
    expect_refused([&] { tokenizer.encode("a\xff"); }, "a prompt that is not UTF-8");
}

}  // namespace

int main() {
    return kinomtl::test::run("tokenizer", [] {
        check_derivation();
        check_encodings();
        check_token_bytes();
        check_refusals();
    });
}
