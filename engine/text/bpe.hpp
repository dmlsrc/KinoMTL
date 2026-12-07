// SentencePiece's BPE encoding, ported from its C++ sources (the notice is in bpe.cpp): the ids of
// a sentence under a BPE model whose normalizer is the identity, as the derived Gemma tokenizers
// are (text/tokenizer.hpp). Only encoding to ids is ported.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kinomtl::text {

// A piece's type, numbered as sentencepiece_model.proto numbers them.
enum class PieceType : std::uint8_t {
    normal = 1,
    unknown = 2,
    control = 3,
    user_defined = 4,
    unused = 5,
    byte = 6,
};

// One piece of a model: its UTF-8 text, its merge score (larger merges first) and its type. A
// byte piece's text is <0xXX>, two upper-case hex digits.
struct Piece {
    std::string text;
    float score = 0.0f;
    PieceType type = PieceType::normal;
};

// An id of an encoding with the bytes [begin, end) of the text it came from, as the text was
// given, before normalization.
struct Token {
    int id = 0;
    std::size_t begin = 0;
    std::size_t end = 0;

    bool operator==(const Token&) const = default;
};

// A BPE model over pieces whose ids are their positions, with SentencePiece's identity normalizer:
// no character map, no dummy prefix, extra whitespace kept, each space escaped as U+2581.
class BpeModel {
   public:
    // Throws kinomtl::Error wherever SentencePiece refuses to load the model: an empty piece, one
    // of 8000 bytes or more, one holding a NUL (except a lone NUL with byte fallback, which is
    // ignored), a piece defined twice, a second unknown piece, a byte piece without byte fallback,
    // byte fallback without all 256 byte pieces, or neither an unknown piece nor byte fallback.
    BpeModel(std::vector<Piece> pieces, bool byte_fallback);
    BpeModel(const BpeModel&) = delete;
    BpeModel& operator=(const BpeModel&) = delete;

    // The ids SentencePieceProcessor::EncodeAsIds gives for `text`: the text normalized, split
    // into symbols (each user-defined piece the text holds, longest first, as one symbol that
    // never merges, every other character a symbol of its own), the adjacent pair whose merged
    // piece scores highest merged first, leftmost among equals, until no adjacent pair merges
    // into a piece; then each piece the model lacks given as the pieces of its bytes with byte
    // fallback, or a run of them as one unknown id without. Throws kinomtl::Error for text that
    // is not valid UTF-8.
    std::vector<int> encode(std::string_view text) const;
    // encode()'s ids, each with the bytes of `text` it came from: a piece's characters, a space
    // the U+2581 it became, a byte-fallback id its one byte (the bytes of a U+2581 each the
    // space), and one unknown id the whole run of unknown pieces it stands for.
    std::vector<Token> encode_tokens(std::string_view text) const;

    std::size_t size() const noexcept { return pieces_.size(); }
    const Piece& piece(int id) const { return pieces_.at(static_cast<std::size_t>(id)); }
    // The unknown piece's id, or -1 without one.
    int unknown_id() const noexcept { return unknown_id_; }
    // The id of the piece `text`, or unknown_id() for text that is not a piece.
    int id_of(std::string_view text) const;

   private:
    struct Symbol;
    struct Pair;

    // The bytes of the longest user-defined piece `text` starts with, or of its first character,
    // and whether a user-defined piece matched.
    std::size_t prefix_match(std::string_view text, bool* found) const;
    bool mergeable(int id) const;
    // bpe::Model::SampleEncode without dropout: the normalized text's pieces with their ids.
    std::vector<std::pair<std::string_view, int>> merge(std::string_view normalized) const;

    std::vector<Piece> pieces_;
    bool byte_fallback_;
    int unknown_id_ = -1;
    std::unordered_map<std::string_view, int> ids_;  // views into pieces_
    std::unordered_set<std::string_view> user_defined_;
    std::vector<std::size_t> user_defined_lengths_;  // longest first
    std::array<int, 256> byte_ids_{};
};

}  // namespace kinomtl::text
