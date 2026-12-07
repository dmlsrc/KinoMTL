#include "engine/text/tokenizer.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>

#include "engine/runtime/safetensors.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::text {

namespace {

constexpr Require require("tokenizer: ");

constexpr std::string_view kSpaceSymbol = "\xe2\x96\x81";  // U+2581

// ^<0x[0-9A-F]{2}>$
bool is_byte_piece(std::string_view piece) {
    const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F'); };
    return piece.size() == 6 && piece.starts_with("<0x") && piece[5] == '>' && hex(piece[3]) &&
           hex(piece[4]);
}

bool is_run_of(std::string_view piece, char c) {
    return !piece.empty() && piece.find_first_not_of(c) == std::string_view::npos;
}

// ^(?:\n+|\t+|\r+| +|\u2581{2,})$
bool is_whitespace_run(std::string_view piece) {
    if (is_run_of(piece, '\n') || is_run_of(piece, '\t') || is_run_of(piece, '\r') ||
        is_run_of(piece, ' ')) {
        return true;
    }
    if (piece.size() < 2 * kSpaceSymbol.size() || piece.size() % kSpaceSymbol.size() != 0) {
        return false;
    }
    for (std::size_t i = 0; i < piece.size(); i += kSpaceSymbol.size()) {
        if (piece.substr(i, kSpaceSymbol.size()) != kSpaceSymbol) {
            return false;
        }
    }
    return true;
}

// ^(?:<unused\d+>|<\|[^<>]*>|<[^<>|]*\|>|<mask>|\[multimodal\]|\n+|\t+|\r+| +|\u2581{2,})$, \d any
// of Unicode's decimal digits: the shapes of reserved pieces, which end the normal block at the end
// of the vocabulary.
bool is_reserved_shape(std::string_view piece) {
    if (piece.size() > 8 && piece.starts_with("<unused") && piece.back() == '>') {
        const std::string_view digits = piece.substr(7, piece.size() - 8);
        bool all = true;
        for (std::size_t at = 0; at < digits.size() && all;) {
            const std::optional<char32_t> point = next_code_point(digits, at);
            all = point && decimal_digit(*point) >= 0;
        }
        if (all) {
            return true;
        }
    }
    if (piece.size() >= 3 && piece.starts_with("<|") && piece.back() == '>' &&
        piece.substr(2, piece.size() - 3).find_first_of("<>") == std::string_view::npos) {
        return true;
    }
    if (piece.size() >= 3 && piece.front() == '<' && piece.ends_with("|>") &&
        piece.substr(1, piece.size() - 3).find_first_of("<>|") == std::string_view::npos) {
        return true;
    }
    return piece == "<mask>" || piece == "[multimodal]" || is_whitespace_run(piece);
}

// The tokenizer.json at `path`, read and parsed.
TokenizerJson parse_tokenizer_file(const std::filesystem::path& path) {
    const std::expected<std::string, std::error_code> bytes = read_whole_file(path);
    if (!bytes) {
        require(false, "cannot read " + path.string() + ": " + bytes.error().message());
    }
    return parse_tokenizer_json(std::as_bytes(std::span(*bytes)));
}

}  // namespace

TokenizerJson load_tokenizer_json(const std::filesystem::path& location) {
    namespace fs = std::filesystem;
    const fs::path path = fs::absolute(location);
    if (fs::is_directory(path)) {
        const fs::path candidate = path / "tokenizer.json";
        require(fs::is_regular_file(candidate),
                "Gemma tokenizer not found at " + candidate.string() + "; expected tokenizer.json");
        return parse_tokenizer_file(candidate);
    }
    require(fs::is_regular_file(path), "no tokenizer source at " + path.string());
    if (path.extension() == ".json") {
        return parse_tokenizer_file(path);
    }
    const runtime::SafetensorsFile file(path);
    const runtime::TensorInfo& tensor = file.tensor("tokenizer_json");
    require(tensor.dtype == runtime::DType::u8, path.string() + ": tokenizer_json is " +
                                                    std::string(runtime::dtype_name(tensor.dtype)) +
                                                    ", not U8");
    return parse_tokenizer_json(file.bytes(tensor));
}

TokenizerDerivation derive_tokenizer(TokenizerJson json) {
    require(json.model_type == "BPE", "unsupported tokenizer model type: " + json.model_type);
    const std::int64_t base = static_cast<std::int64_t>(json.vocab.size());
    std::unordered_map<std::string_view, std::int64_t> by_piece;
    by_piece.reserve(json.vocab.size());
    for (std::int64_t i = 0; i < base; ++i) {
        by_piece[json.vocab[static_cast<std::size_t>(i)]] = i;
    }

    // The added tokens: id -> content, and which are special.
    std::map<std::int64_t, std::string> added;
    std::set<std::int64_t> declared_special;
    for (const TokenizerJson::AddedToken& token : json.added_tokens) {
        added.emplace(token.id, token.content);
        if (token.special) {
            declared_special.insert(token.id);
        }
    }
    std::int64_t next_appended = base;
    std::vector<std::string> appended;
    for (const auto& [index, content] : added) {
        if (index < base) {
            require(json.vocab[static_cast<std::size_t>(index)] == content,
                    "added tokens disagree with the vocabulary");
            continue;
        }
        require(index == next_appended++, "appended token ids must be dense");
        require(!by_piece.contains(content), "an appended token repeats a vocabulary piece");
        appended.push_back(content);
    }

    TokenizerDerivation out;
    std::vector<std::string_view> pieces(json.vocab.begin(), json.vocab.end());
    pieces.insert(pieces.end(), appended.begin(), appended.end());
    for (std::size_t k = 0; k < appended.size(); ++k) {
        by_piece[appended[k]] = base + static_cast<std::int64_t>(k);
    }
    const std::int64_t count = static_cast<std::int64_t>(pieces.size());

    std::vector<std::int64_t> byte_ids;
    for (std::int64_t i = 0; i < count; ++i) {
        if (is_byte_piece(pieces[static_cast<std::size_t>(i)])) {
            byte_ids.push_back(i);
        }
    }
    require(byte_ids.size() == 256 && byte_ids.back() - byte_ids.front() == 255,
            "expected one contiguous 256-piece byte-fallback block");
    const std::int64_t first_normal = byte_ids.back() + 1;
    std::int64_t last_normal = base - 1;
    while (last_normal >= first_normal &&
           is_reserved_shape(pieces[static_cast<std::size_t>(last_normal)])) {
        --last_normal;
    }

    const std::string& unknown = json.unk_token;
    require(by_piece.contains(unknown), "has no valid unknown token");
    for (const std::string_view special :
         {std::string_view("<pad>"), std::string_view("<eos>"), std::string_view("<bos>")}) {
        require(by_piece.contains(special),
                "the tokenizer JSON is missing special token " + std::string(special));
    }

    out.byte_fallback = json.byte_fallback;
    out.model_vocab_size = base;
    out.first_normal = first_normal;
    out.last_normal = last_normal;
    const auto id = [&](std::string_view text) { return static_cast<int>(by_piece.at(text)); };
    out.pad_id = id("<pad>");
    out.eos_id = id("<eos>");
    out.bos_id = id("<bos>");
    out.unk_id = id(unknown);

    // The pieces take the vocabulary's strings over, so nothing reads `pieces` or `by_piece`
    // after this.
    out.pieces.reserve(pieces.size());
    for (std::int64_t i = 0; i < count; ++i) {
        const std::string_view text = pieces[static_cast<std::size_t>(i)];
        Piece piece{"", 0.0f, PieceType::normal};
        if (is_byte_piece(text)) {
            piece.type = PieceType::byte;
        } else if (i == out.unk_id) {
            piece.type = PieceType::unknown;
        } else if (added.contains(i) || is_whitespace_run(text)) {
            piece.type = PieceType::user_defined;
        } else if (i >= first_normal && i <= last_normal) {
            piece.score = -static_cast<float>(i - first_normal);
        } else {
            piece.score = -static_cast<float>(count + i);
        }
        piece.text = i < base ? std::move(json.vocab[static_cast<std::size_t>(i)])
                              : appended[static_cast<std::size_t>(i - base)];
        out.pieces.push_back(std::move(piece));
    }
    std::set<int> specials{out.pad_id, out.eos_id, out.bos_id, out.unk_id};
    for (const std::int64_t index : declared_special) {
        specials.insert(static_cast<int>(index));
    }
    out.special_token_ids.assign(specials.begin(), specials.end());
    for (const auto& [index, content] : added) {
        out.added_tokens.emplace_back(content, static_cast<int>(index));
    }
    out.prepends_bos = json.post_processor_prepends_bos;
    if (added.contains(out.unk_id)) {
        out.literal_tokens.emplace_back(unknown, out.unk_id);
    }
    return out;
}

GemmaTokenizer::GemmaTokenizer(TokenizerDerivation derivation)
    : model_(std::make_unique<BpeModel>(std::move(derivation.pieces), derivation.byte_fallback)),
      bos_id_(derivation.bos_id),
      pad_id_(derivation.pad_id),
      prepends_bos_(derivation.prepends_bos),
      literal_tokens_(derivation.literal_tokens) {
    // Literals are matched longest first; a stable sort keeps equal lengths in the derivation's
    // order.
    std::stable_sort(literal_tokens_.begin(), literal_tokens_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

std::vector<Token> GemmaTokenizer::encode_text(std::string_view text) const {
    std::vector<Token> tokens;
    // The BPE model's tokens of text [from, to), their bytes counted from text's first.
    const auto encode_segment = [&](std::size_t from, std::size_t to) {
        for (Token token : model_->encode_tokens(text.substr(from, to - from))) {
            token.begin += from;
            token.end += from;
            tokens.push_back(token);
        }
    };
    std::size_t segment = 0;
    std::size_t at = 0;
    while (at < text.size() && !literal_tokens_.empty()) {
        const auto literal = std::find_if(
            literal_tokens_.begin(), literal_tokens_.end(),
            [&](const auto& token) { return text.substr(at).starts_with(token.first); });
        if (literal == literal_tokens_.end()) {
            ++at;
            continue;
        }
        encode_segment(segment, at);
        tokens.push_back({literal->second, at, at + literal->first.size()});
        at += literal->first.size();
        segment = at;
    }
    encode_segment(segment, text.size());
    return tokens;
}

std::vector<Token> GemmaTokenizer::encode_tokens(std::string_view prompt,
                                                 std::size_t max_length) const {
    require(max_length > 0, "max_length must be positive");
    require(is_valid_utf8(prompt), "the prompt is not valid UTF-8");
    const std::string_view stripped = strip_white_space(prompt);
    std::vector<Token> tokens = encode_text(stripped);
    // The stripped text starts after white space only, so its first occurrence is where it lies.
    const std::size_t offset = stripped.empty() ? 0 : prompt.find(stripped);
    for (Token& token : tokens) {
        token.begin += offset;
        token.end += offset;
    }
    const Token bos{bos_id_, 0, 0};
    if (prepends_bos_) {
        tokens.insert(tokens.begin(), bos);
    }
    if (tokens.size() > max_length) {
        tokens.resize(max_length);
    }
    if (tokens.empty() || tokens.front().id != bos_id_) {
        tokens.insert(tokens.begin(), bos);
        if (tokens.size() > max_length) {
            tokens.resize(max_length);
        }
    }
    return tokens;
}

std::vector<int> GemmaTokenizer::encode(std::string_view prompt, std::size_t max_length) const {
    std::vector<int> ids;
    for (const Token& token : encode_tokens(prompt, max_length)) {
        ids.push_back(token.id);
    }
    return ids;
}

}  // namespace kinomtl::text
