// Ported from SentencePiece, https://github.com/google/sentencepiece, revision
// bcd4d8c92fa667df2e560fc84291331ce355bf0e (2026-10-20), whose sources carry this notice:
//
//   Copyright 2016 Google Inc.
//
//   Licensed under the Apache License, Version 2.0 (the "License");
//   you may not use this file except in compliance with the License.
//   You may obtain a copy of the License at
//
//       http://www.apache.org/licenses/LICENSE-2.0
//
//   Unless required by applicable law or agreed to in writing, software
//   distributed under the License is distributed on an "AS IS" BASIS,
//   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//   See the License for the specific language governing permissions and
//   limitations under the License.
//
// What is ported, and from where:
//   src/bpe_model.cc                bpe::Model::SampleEncode without dropout: the split into
//                                   symbols, the merge agenda and its order, the resegmentation
//   src/model_interface.cc          ModelInterface::InitializePieces' checks and piece map,
//                                   ByteToPiece and PieceToByte
//   src/normalizer.cc               Normalizer::Normalize for an identity spec without a dummy
//                                   prefix or whitespace removal, PrefixMatcher::PrefixMatch
//   src/sentencepiece_processor.cc  Load's rule for a lone NUL piece, the unknown id, and
//                                   EncodeOptimized's loop for ids
//   src/util.h                      OneCharLen
//
// Changes (KinoMTL, 2026-10-24): rewritten on std:: types in place of Abseil, the Protobuf model
// class and the Darts trie, whose longest-prefix match of user-defined pieces becomes hash lookups
// by length; load errors thrown as kinomtl::Error; invalid UTF-8 refused instead of replaced
// with U+FFFD; everything else left out: other model types, other normalizers, dropout, n-best and
// sampled encoding, extra options and decoding. Added (KinoMTL, 2026-11-19): each id's bytes of
// the text (encode_tokens), counted along the pieces in place of SentencePiece's offsets.
#include "engine/text/bpe.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <format>
#include <functional>
#include <queue>
#include <utility>

#include "kinomtl/error.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::text {

namespace {

constexpr std::string_view kSpaceSymbol = "\xe2\x96\x81";  // U+2581, which a space becomes
// bpe_model.cc: the deepest resegmentation, a guard against models with endless merge chains.
constexpr int kMaxResegmentDepth = 100;
// model_interface.cc: every piece is shorter than this, in bytes.
constexpr std::size_t kMaxPieceSize = 8000;

constexpr Require require("tokenizer: ");

// util.h OneCharLen: a UTF-8 character's length from its first byte.
std::size_t one_char_length(char first) {
    static constexpr std::string_view lengths = "\1\1\1\1\1\1\1\1\1\1\1\1\2\2\3\4";
    return static_cast<std::size_t>(lengths[static_cast<unsigned char>(first) >> 4]);
}

// ByteToPiece: <0xXX>, the hex digits upper-case.
std::string byte_piece(unsigned value) { return std::format("<0x{:02X}>", value); }

// PieceToByte: the byte a byte piece names, or -1 for any other text.
int piece_byte(std::string_view piece) {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>') {
        return -1;
    }
    int value = 0;
    for (const char c : piece.substr(3, 2)) {
        value *= 16;
        if (c >= '0' && c <= '9') {
            value += c - '0';
        } else if (c >= 'A' && c <= 'F') {
            value += c - 'A' + 10;
        } else {
            return -1;
        }
    }
    return value;
}

}  // namespace

// bpe_model.cc's Symbol: a run of the normalized text, linked to its neighbors; merged symbols
// leave an empty piece behind.
struct BpeModel::Symbol {
    int prev = -1;        // -1 for the first
    int next = -1;        // -1 for the last
    bool freeze = false;  // a user-defined piece, which never merges
    std::string_view piece;
};

// bpe_model.cc's SymbolPair: a merge candidate, the symbols at left and right, its merged piece's
// score and length.
struct BpeModel::Pair {
    float score = 0.0f;
    std::uint32_t left = 0;
    int right = 0;
    unsigned size = 0;
};

namespace {

// bpe_model.cc's SymbolPairComparator: whether pair a ranks below pair b on the agenda, by score
// compared as upstream compares it, through the IEEE bit patterns (so -0 ranks below +0), and at
// equal scores the pair further right below.
template <class Pair>
bool ranks_below(const Pair& a, const Pair& b) {
    const auto i1 = std::bit_cast<std::int32_t>(a.score);
    const auto i2 = std::bit_cast<std::int32_t>(b.score);
    if ((i1 & i2) < 0) {
        // Both negative: the integer order of negative floats is the reverse of theirs.
        return i1 > i2 || (i1 == i2 && a.left > b.left);
    }
    bool score_less = false;
    if ((i1 ^ i2) < 0) {
        score_less = i1 < 0;
    } else {
        score_less = i1 < i2;
    }
    return score_less || (i1 == i2 && a.left > b.left);
}

}  // namespace

BpeModel::BpeModel(std::vector<Piece> pieces, bool byte_fallback)
    : pieces_(std::move(pieces)), byte_fallback_(byte_fallback) {
    const std::string_view nul("\0", 1);
    // SentencePieceProcessor::Load: with byte fallback, a lone NUL piece, which third-party
    // converters write beside <0x00>, is unused and never matched.
    if (byte_fallback_) {
        for (Piece& piece : pieces_) {
            if (piece.text == nul) {
                piece.type = PieceType::unused;
            }
        }
    }
    for (std::size_t i = 0; i < pieces_.size(); ++i) {
        if (pieces_[i].text.size() >= kMaxPieceSize) {
            require(false, "piece " + std::to_string(i) + " is too long");
        }
    }
    std::array<bool, 256> byte_found{};
    std::unordered_set<std::size_t> lengths;
    for (std::size_t i = 0; i < pieces_.size(); ++i) {
        const Piece& piece = pieces_[i];
        const int id = static_cast<int>(i);
        if (piece.text.empty()) {
            require(false, "piece " + std::to_string(i) + " is empty");
        }
        if (piece.text == nul && piece.type == PieceType::unused) {
            continue;
        }
        require(piece.text.find('\0') == std::string::npos,
                "piece " + std::to_string(i) + " holds a NUL");
        require(ids_.emplace(piece.text, id).second, piece.text + " is defined twice");
        if (piece.type == PieceType::user_defined) {
            user_defined_.insert(piece.text);
            lengths.insert(piece.text.size());
        }
        if (piece.type == PieceType::unknown) {
            require(unknown_id_ < 0, "the unknown piece is defined twice");
            unknown_id_ = id;
        }
        if (piece.type == PieceType::byte) {
            require(byte_fallback_, "byte piece " + piece.text + " without byte fallback");
            const int value = piece_byte(piece.text);
            require(value >= 0, "byte piece " + piece.text + " is invalid");
            byte_found[value] = true;
        }
    }
    require(unknown_id_ >= 0 || byte_fallback_, "the unknown piece is not defined");
    if (byte_fallback_) {
        for (unsigned value = 0; value < 256; ++value) {
            require(byte_found[value], "byte fallback without all 256 byte pieces");
            byte_ids_[value] = id_of(byte_piece(value));
        }
    }
    user_defined_lengths_.assign(lengths.begin(), lengths.end());
    std::sort(user_defined_lengths_.begin(), user_defined_lengths_.end(), std::greater<>());
}

int BpeModel::id_of(std::string_view text) const {
    const auto found = ids_.find(text);
    return found != ids_.end() ? found->second : unknown_id_;
}

std::size_t BpeModel::prefix_match(std::string_view text, bool* found) const {
    for (const std::size_t length : user_defined_lengths_) {
        if (length <= text.size() && user_defined_.contains(text.substr(0, length))) {
            *found = true;
            return length;
        }
    }
    *found = false;
    return std::min(text.size(), one_char_length(text.front()));
}

// IsReservedId's complement: the types BPE may merge into.
bool BpeModel::mergeable(int id) const {
    const PieceType type = pieces_[static_cast<std::size_t>(id)].type;
    return type == PieceType::normal || type == PieceType::user_defined ||
           type == PieceType::unused;
}

std::vector<std::pair<std::string_view, int>> BpeModel::merge(std::string_view normalized) const {
    using Result = std::vector<std::pair<std::string_view, int>>;
    if (normalized.empty()) {
        return {};
    }
    // Each user-defined piece the text holds, longest first, is one frozen symbol; every other
    // character is a symbol of its own.
    std::vector<Symbol> symbols;
    symbols.reserve(normalized.size());
    int index = 0;
    while (!normalized.empty()) {
        Symbol symbol;
        const std::size_t length = prefix_match(normalized, &symbol.freeze);
        symbol.piece = normalized.substr(0, length);
        symbol.prev = index == 0 ? -1 : index - 1;
        normalized.remove_prefix(length);
        symbol.next = normalized.empty() ? -1 : index + 1;
        ++index;
        symbols.push_back(symbol);
    }

    const auto type_of = [this](int id) { return pieces_[static_cast<std::size_t>(id)].type; };
    // Merged pieces of unused type, for resegmentation: each with the two pieces it merged.
    std::unordered_map<std::string_view, std::pair<std::string_view, std::string_view>> rev_merge;
    const auto order = [](const Pair& a, const Pair& b) { return ranks_below(a, b); };
    std::priority_queue<Pair, std::vector<Pair>, decltype(order)> agenda(order);
    // The pair of symbols left and right, onto the agenda when their merged piece may merge.
    const auto add_pair = [&](int left, int right) {
        if (left == -1 || right == -1) {
            return;
        }
        const Symbol& left_symbol = symbols[static_cast<std::size_t>(left)];
        const Symbol& right_symbol = symbols[static_cast<std::size_t>(right)];
        if (left_symbol.freeze || right_symbol.freeze) {
            return;
        }
        const std::string_view piece(left_symbol.piece.data(),
                                     left_symbol.piece.size() + right_symbol.piece.size());
        const int id = id_of(piece);
        if (id == unknown_id_ || !mergeable(id)) {
            return;
        }
        agenda.push(Pair{pieces_[static_cast<std::size_t>(id)].score,
                         static_cast<std::uint32_t>(left), right,
                         static_cast<unsigned>(piece.size())});
        if (type_of(id) == PieceType::unused) {
            rev_merge[piece] = {left_symbol.piece, right_symbol.piece};
        }
    };
    for (std::size_t right = 1; right < symbols.size(); ++right) {
        add_pair(static_cast<int>(right - 1), static_cast<int>(right));
    }

    while (!agenda.empty()) {
        const Pair top = agenda.top();
        agenda.pop();
        Symbol& left_symbol = symbols[top.left];
        Symbol& right_symbol = symbols[static_cast<std::size_t>(top.right)];
        // A pair is stale once either symbol merged into another or grew.
        if (left_symbol.piece.empty() || right_symbol.piece.empty() ||
            left_symbol.piece.size() + right_symbol.piece.size() != top.size) {
            continue;
        }
        left_symbol.piece = std::string_view(left_symbol.piece.data(),
                                             left_symbol.piece.size() + right_symbol.piece.size());
        left_symbol.next = right_symbol.next;
        if (right_symbol.next >= 0) {
            symbols[static_cast<std::size_t>(right_symbol.next)].prev = static_cast<int>(top.left);
        }
        right_symbol.piece = std::string_view();
        add_pair(left_symbol.prev, static_cast<int>(top.left));
        add_pair(static_cast<int>(top.left), left_symbol.next);
    }

    // Each symbol's piece and id; a merged piece of unused type splits back into the pieces it
    // merged, and a piece the model lacks takes the unknown id.
    Result output;
    output.reserve(symbols.size());
    const auto resegment = [&](const auto& self, std::string_view piece, int depth) -> void {
        const int id = id_of(piece);
        if (depth > kMaxResegmentDepth) {
            output.emplace_back(piece, id);
            return;
        }
        if (id == unknown_id_ || !mergeable(id)) {
            output.emplace_back(piece, unknown_id_);
            return;
        }
        if (type_of(id) != PieceType::unused) {
            output.emplace_back(piece, id);
            return;
        }
        const auto parts = rev_merge.find(piece);
        if (parts == rev_merge.end()) {
            output.emplace_back(piece, unknown_id_);
            return;
        }
        self(self, parts->second.first, depth + 1);
        self(self, parts->second.second, depth + 1);
    };
    for (int at = 0; at != -1; at = symbols[static_cast<std::size_t>(at)].next) {
        resegment(resegment, symbols[static_cast<std::size_t>(at)].piece, 0);
    }
    return output;
}

std::vector<int> BpeModel::encode(std::string_view text) const {
    std::vector<int> ids;
    for (const Token& token : encode_tokens(text)) {
        ids.push_back(token.id);
    }
    return ids;
}

std::vector<Token> BpeModel::encode_tokens(std::string_view text) const {
    require(is_valid_utf8(text), "the text is not valid UTF-8");
    if (text.empty()) {
        return {};
    }
    // The identity normalizer without a dummy prefix or whitespace removal escapes each space;
    // `origin` holds each normalized byte's byte of the text.
    std::string normalized;
    std::vector<std::size_t> origin;
    normalized.reserve(text.size() * 3 / 2);
    origin.reserve(text.size() * 3 / 2);
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == ' ') {
            normalized.append(kSpaceSymbol);
            origin.insert(origin.end(), kSpaceSymbol.size(), i);
        } else {
            normalized.push_back(text[i]);
            origin.push_back(i);
        }
    }
    // A token of `count` normalized bytes from `first`: its id and the text's bytes they came from.
    const auto token = [&](int id, std::size_t first, std::size_t count) {
        return Token{id, origin[first], origin[first + count - 1] + 1};
    };
    const auto is_type = [this](int id, PieceType type) {
        return id >= 0 && static_cast<std::size_t>(id) < pieces_.size() &&
               pieces_[static_cast<std::size_t>(id)].type == type;
    };
    std::vector<Token> tokens;
    bool previous_unknown = false;
    // The pieces cover the normalized text in order, each from where the one before ended; a
    // resegmented piece's view may lie at another occurrence of its text.
    std::size_t at = 0;
    for (const auto& [piece, id] : merge(normalized)) {
        require(!piece.empty(), "an empty piece");
        const std::size_t first = at;
        at += piece.size();
        if (is_type(id, PieceType::control)) {
            tokens.push_back(token(id, first, piece.size()));
            previous_unknown = false;
            continue;
        }
        const bool unknown = id == unknown_id_ || is_type(id, PieceType::unknown);
        if (unknown && byte_fallback_) {
            for (std::size_t b = 0; b < piece.size(); ++b) {
                tokens.push_back(
                    token(byte_ids_[static_cast<unsigned char>(piece[b])], first + b, 1));
            }
        } else if (!previous_unknown || !unknown) {
            tokens.push_back(token(id, first, piece.size()));
        } else {
            // Without byte fallback a run of unknown pieces is one unknown id, which spans it.
            tokens.back().end = token(id, first, piece.size()).end;
        }
        previous_unknown = unknown;
    }
    return tokens;
}

}  // namespace kinomtl::text
