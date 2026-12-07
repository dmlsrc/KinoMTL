// Where a run's prompt comes from, and the prompt it resolves to, as --prompt, --prompt-file and
// --prompt-unconditional give it.
#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace kinomtl::config {

// One complete prompt from a UTF-8 text file, as --prompt-file and prompt_file read it, for the
// configuration and the developer commands alike: a leading ~ names a home folder; one UTF-8 BOM
// is dropped; each line ending, \r\n and a lone \r included, reads as \n; Unicode's whitespace is
// stripped from both ends, and the line breaks inside are kept. Throws kinomtl::Error for a path
// that is not a file or does not read, bytes that are not UTF-8, or text that is empty or holds a
// NUL.
std::string read_prompt_file(const std::filesystem::path& value);

// Where a run's prompt comes from: --prompt, --prompt-file and --prompt-unconditional.
struct PromptSource {
    std::optional<std::string> text;
    std::filesystem::path file;
    bool unconditional = false;

    bool given() const noexcept { return text.has_value() || !file.empty() || unconditional; }
};

// The prompt: the text with Unicode's whitespace stripped from both ends, the file's
// (read_prompt_file), or the empty prompt of an unconditional run. Throws kinomtl::Error for a text
// and a file both, an unconditional run with a nonempty text or a file, and an empty prompt
// otherwise.
std::string resolve_prompt(const PromptSource& source);

}  // namespace kinomtl::config
