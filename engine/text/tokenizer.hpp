// Gemma tokenizers: a SentencePiece BPE model derived in memory from a Hugging Face tokenizer.json,
// and the encoding of a prompt with it. The tokenizer.json is a file, a folder's tokenizer.json, or
// the U8 tensor `tokenizer_json` of a safetensors file (load_tokenizer_json).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/text/bpe.hpp"

namespace kinomtl::text {

// The parts of a tokenizer.json that the derivation reads, with JSON's types checked.
struct TokenizerJson {
    struct AddedToken {
        std::int64_t id = 0;
        std::string content;
        bool special = false;
    };

    std::string model_type;          // model.type
    std::vector<std::string> vocab;  // model.vocab's pieces by id, which are dense from 0
    // model.unk_token, or <unk> where it is missing, null, false, 0 or empty.
    std::string unk_token;
    // model.byte_fallback: false where it is null, false, 0 or empty, true for any other value and
    // where it is missing.
    bool byte_fallback = true;
    std::vector<AddedToken> added_tokens;  // in file order
    // Whether the post-processor's single-sequence template starts with the special token <bos>.
    bool post_processor_prepends_bos = false;
};

// Parses tokenizer.json bytes (json.hpp; Foundation's parser would drop a leading U+FEFF
// from pieces). Throws kinomtl::Error for invalid JSON, or where the derivation refuses a field: a
// root, model, vocabulary or added-token entry that is not an object, a vocabulary id that is not a
// non-negative integer or repeats, ids that are not dense, added tokens that are not an array, an
// added token whose id, content or special flag has the wrong type, an added id repeated with other
// content, or an unknown token that is not a string.
TokenizerJson parse_tokenizer_json(std::span<const std::byte> json);

// The tokenizer.json of `location`, parsed: a directory's tokenizer.json, a .json file, or the U8
// tensor tokenizer_json of a safetensors file, parsed in place through the file's mapping. Throws
// kinomtl::Error when there is none, or as parse_tokenizer_json does.
TokenizerJson load_tokenizer_json(const std::filesystem::path& location);

// The derived SentencePiece model and the policy the tokenizer reads beside it.
struct TokenizerDerivation {
    std::vector<Piece> pieces;  // by id: the vocabulary, then the added tokens past it
    bool byte_fallback = true;
    std::int64_t model_vocab_size = 0;  // the vocabulary's pieces, before added tokens
    std::int64_t first_normal = 0;      // the normal block: the piece after the byte block,
    std::int64_t last_normal = 0;       // to the last vocabulary piece of no reserved shape
    int pad_id = 0, eos_id = 0, bos_id = 0, unk_id = 0;
    std::vector<int> special_token_ids;  // the declared special tokens and the four above
    std::vector<std::pair<std::string, int>> added_tokens;  // content and id, by id
    bool prepends_bos = false;                              // the post-processor's BOS policy
    // Tokens the tokenizer matches in the prompt itself: the unknown token when it is an added
    // token, since SentencePiece never matches the unknown piece in text.
    std::vector<std::pair<std::string, int>> literal_tokens;
};

// The SentencePiece model derived from `json`. The pieces' types: byte pieces <0xXX>, the unknown
// token, added tokens and whitespace runs (newlines, tabs, carriage returns or spaces, or two or
// more U+2581) as user-defined, and every other piece normal, scored -(id - first_normal) inside
// the normal block and -(pieces + id) outside it. Throws kinomtl::Error where the derivation fails:
// a model that is not BPE, added tokens that disagree with the vocabulary, appended ids that are
// not dense or repeat a piece, no single contiguous block of 256 byte pieces, a missing unknown
// token, or a missing <pad>, <eos> or <bos>.
TokenizerDerivation derive_tokenizer(TokenizerJson json);

// A Gemma tokenizer, for encoding prompts.
class GemmaTokenizer {
   public:
    // Throws kinomtl::Error where SentencePiece refuses the derived model (text/bpe.hpp).
    explicit GemmaTokenizer(TokenizerDerivation derivation);

    // The prompt's ids: the prompt with its whitespace taken off both ends
    // (strip_white_space); split at the literal tokens, each the id it names, the text
    // between them encoded by the BPE model; the post-processor's BOS first if it adds one; cut to
    // `max_length`; and a BOS put first, then cut again, unless the ids start with one. Throws
    // kinomtl::Error for a prompt that is not valid UTF-8 or a `max_length` of 0.
    std::vector<int> encode(std::string_view prompt, std::size_t max_length = 1024) const;
    // encode()'s ids, each with the bytes of `prompt` it came from (BpeModel::encode_tokens): a
    // literal token its text, and a BOS none, an empty range at 0.
    std::vector<Token> encode_tokens(std::string_view prompt, std::size_t max_length = 1024) const;

    int bos_id() const noexcept { return bos_id_; }
    int pad_id() const noexcept { return pad_id_; }
    const BpeModel& model() const noexcept { return *model_; }

   private:
    // The tokens of `text`, their bytes counted from `text`'s first.
    std::vector<Token> encode_text(std::string_view text) const;

    std::unique_ptr<BpeModel> model_;
    int bos_id_ = 0;
    int pad_id_ = 0;
    bool prepends_bos_ = false;
    std::vector<std::pair<std::string, int>> literal_tokens_;  // longest first
};

}  // namespace kinomtl::text
