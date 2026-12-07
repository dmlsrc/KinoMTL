// A small tokenizer.json for the tokenizer and prompt tests, in the shape of Gemma 4's tokenizer:
// a BPE model with byte fallback, its added tokens, and a post-processor with or without a leading
// BOS.
#pragma once

#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kinomtl::test {

// U+2581, which a space becomes, and two characters, written as their UTF-8 bytes.
inline constexpr std::string_view kSpace = "\xe2\x96\x81";
inline constexpr std::string_view kSun = "\xe6\x97\xa5";  // U+65E5

// The vocabulary by id: specials, a normal piece before the byte block (outside the normal
// block), 256 byte pieces, the normal block, and reserved shapes at its end. Past it, one added
// token is appended.
inline std::vector<std::string> tokenizer_vocabulary() {
    std::vector<std::string> pieces = {"<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "zz"};
    for (int b = 0; b < 256; ++b) {
        pieces.emplace_back(std::format("<0x{:02X}>", b));
    }
    for (const std::string_view piece :
         {kSpace, std::string_view("a"), std::string_view("b"), std::string_view("c"),
          std::string_view("bc"), std::string_view("ab")}) {
        pieces.emplace_back(piece);
    }
    pieces.push_back(std::string(kSpace) + "a");
    for (const char* piece : {"aa", "1", "2", "x", "z", "y", "zy", "\n", "\n\n"}) {
        pieces.emplace_back(piece);
    }
    pieces.push_back(std::string(kSpace) + std::string(kSpace));
    pieces.emplace_back("\t");
    pieces.emplace_back(kSun);
    pieces.emplace_back("\ta");  // a normal piece that starts with a user-defined one
    for (const char* piece : {"<|tool>", "<unused0>", "<unused1>"}) {
        pieces.emplace_back(piece);
    }
    return pieces;
}

inline constexpr int kTool = 282;
inline constexpr int kExtra = 285;  // the appended token's id, the vocabulary's size

inline std::string json_string(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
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
            case '\t':
                out += "\\t";
                break;
            default:
                out += c;
        }
    }
    return out + "\"";
}

struct TokenizerVariant {
    std::string model_type = "BPE";
    bool prepend_bos = false;
    std::vector<std::string> vocab = tokenizer_vocabulary();
};

inline std::string tokenizer_json(const TokenizerVariant& variant) {
    std::string json = "{\"version\": \"1.0\", \"added_tokens\": [";
    const std::vector<std::pair<int, std::string>> added = {
        {0, "<pad>"},  {1, "<eos>"},       {2, "<bos>"},       {3, "<unk>"},
        {4, "<mask>"}, {kTool, "<|tool>"}, {kExtra, "<extra>"}};
    for (std::size_t i = 0; i < added.size(); ++i) {
        json += (i ? ", " : "") + std::string("{\"id\": ") + std::to_string(added[i].first) +
                ", \"content\": " + json_string(added[i].second) + ", \"special\": true}";
    }
    json += "], \"post_processor\": {\"type\": \"TemplateProcessing\", \"single\": [";
    if (variant.prepend_bos) {
        json += "{\"SpecialToken\": {\"id\": \"<bos>\", \"type_id\": 0}}, ";
    }
    json += "{\"Sequence\": {\"id\": \"A\", \"type_id\": 0}}]}, \"model\": {\"type\": " +
            json_string(variant.model_type) +
            ", \"unk_token\": \"<unk>\", \"byte_fallback\": true, \"vocab\": {";
    for (std::size_t i = 0; i < variant.vocab.size(); ++i) {
        json += (i ? ", " : "") + json_string(variant.vocab[i]) + ": " + std::to_string(i);
    }
    return json + "}, \"merges\": []}}";
}

}  // namespace kinomtl::test
