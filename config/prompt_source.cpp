#include "config/prompt_source.hpp"

#include <cerrno>
#include <cstring>
#include <string_view>
#include <system_error>

#include "config/user_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::config {

namespace {

constexpr Require require("prompt: ");

}  // namespace

std::string read_prompt_file(const std::filesystem::path& value) {
    // The path with its leading ~ expanded, which names the file in the messages too.
    const std::filesystem::path path = expand_user(value);
    const std::string label = text::display_bytes(path.native());
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        throw Error("no prompt file at " + label);
    }
    const std::expected<std::string, std::error_code> bytes = read_whole_file(path);
    if (!bytes) {
        throw Error("cannot read UTF-8 prompt file " + label + ": " + bytes.error().message());
    }
    std::string_view text = *bytes;
    if (text.starts_with("\xef\xbb\xbf")) {
        text.remove_prefix(3);  // the UTF-8 byte order mark
    }
    try {
        text::check_utf8(text);
    } catch (const Error& decode) {
        throw Error("cannot read UTF-8 prompt file " + label + ": " + decode.what());
    }
    // \r\n and a lone \r read as \n; neither byte occurs inside a UTF-8 sequence.
    std::string lines;
    lines.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        lines.push_back(text[i] == '\r' ? '\n' : text[i]);
        if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
            ++i;
        }
    }
    const std::string_view prompt = text::strip_white_space(lines);
    if (prompt.empty() || prompt.find('\0') != std::string_view::npos) {
        throw Error("prompt file must contain nonempty text without NUL characters: " + label);
    }
    return std::string(prompt);
}

std::string resolve_prompt(const PromptSource& source) {
    require(!(source.text && !source.file.empty()),
            "--prompt and --prompt-file cannot both be given");
    std::string prompt;
    if (!source.file.empty()) {
        prompt = read_prompt_file(source.file);
    } else if (source.text) {
        prompt = std::string(text::strip_white_space(*source.text));
    }
    // A file's prompt is never empty.
    require(!source.unconditional || prompt.empty(),
            "--prompt-unconditional cannot be combined with --prompt or --prompt-file");
    require(source.unconditional || !prompt.empty(),
            "the prompt is empty; --prompt-unconditional generates with an empty prompt");
    return prompt;
}

}  // namespace kinomtl::config
