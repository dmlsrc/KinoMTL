// A run's prompt as its options give it (prompt_source.hpp). A prompt file as --prompt-file reads
// it: a BOM, the whitespace around the text and the line breaks inside it; empty, blank, non-UTF-8
// and NUL files and a missing file refused, with their messages. Beyond these: \r\n and a lone \r
// read as \n, a second BOM is text, ~ is the home folder, and a directory is not a file. The
// options resolve: a text stripped, a file's text, the empty prompt of an unconditional run; a text
// and a file both, an unconditional run with a nonempty text or a file, and an empty prompt
// otherwise refused.
#include "config/prompt_source.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

using test::expect_refused;

using test::thrown;

void write_bytes(const std::filesystem::path& path, std::string_view bytes) {
    std::ofstream(path, std::ios::binary)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void check_prompt_file(const std::filesystem::path& directory) {
    const auto read = [&](std::string_view bytes, const char* name) {
        const std::filesystem::path path = directory / name;
        write_bytes(path, bytes);
        return config::read_prompt_file(path);
    };
    // A file's prompt, and the files refused.
    KINOMTL_EXPECT(read("\xef\xbb\xbf  First line.\nSecond line.\n", "prompt with spaces.txt") ==
                       "First line.\nSecond line.",
                   "a file is one prompt: its BOM dropped, its ends stripped, its lines kept");
    for (const auto& [bytes, what] :
         {std::pair{std::string_view(""), "an empty prompt file"},
          std::pair{std::string_view("  \n"), "a blank prompt file"},
          std::pair{std::string_view("bad\xff"), "a prompt file that is not UTF-8"},
          std::pair{std::string_view("bad\0text", 8), "a prompt file with a NUL"}}) {
        expect_refused([&] { read(bytes, "invalid.txt"); }, what);
    }
    expect_refused([&] { config::read_prompt_file(directory / "missing.txt"); },
                   "a missing prompt file");
    // The refusals' messages.
    const std::string where = directory.string();
    KINOMTL_EXPECT(thrown([&] { config::read_prompt_file(directory / "missing.txt"); }) ==
                       "no prompt file at " + where + "/missing.txt",
                   "a missing file, named in the message");
    KINOMTL_EXPECT(thrown([&] { read("bad\xff", "bad.txt"); }) ==
                       "cannot read UTF-8 prompt file " + where +
                           "/bad.txt: invalid UTF-8 at byte 3 (\\xff): "
                           "invalid start byte",
                   "bytes that are not UTF-8 refused, the first bad byte and its position named");
    KINOMTL_EXPECT(thrown([&] { read(" \n", "blank.txt"); }) ==
                       "prompt file must contain nonempty text without NUL characters: " + where +
                           "/blank.txt",
                   "a blank file refused, named in the message");

    // Line endings, a second BOM, a directory and the home folder.
    KINOMTL_EXPECT(read("one\r\ntwo\rthree\n", "endings.txt") == "one\ntwo\nthree",
                   "\\r\\n and a lone \\r read as \\n");
    KINOMTL_EXPECT(read("\xef\xbb\xbf\xef\xbb\xbfx", "two_boms.txt") == "\xef\xbb\xbfx",
                   "a second BOM is text, which no strip removes");
    expect_refused([&] { config::read_prompt_file(directory); }, "a directory as a prompt file");
    const char* home = std::getenv("HOME");
    const std::string saved = home != nullptr ? home : "";
    setenv("HOME", directory.c_str(), 1);
    write_bytes(directory / "home.txt", "from the home folder");
    const std::string from_home = config::read_prompt_file("~/home.txt");
    if (home != nullptr) {
        setenv("HOME", saved.c_str(), 1);
    } else {
        unsetenv("HOME");
    }
    KINOMTL_EXPECT(from_home == "from the home folder", "~ is the home folder");
}

void check_resolution(const std::filesystem::path& directory) {
    const std::filesystem::path file = directory / "resolved.txt";
    write_bytes(file, "from file");
    const auto source = [](std::optional<std::string> text, std::filesystem::path path,
                           bool unconditional) {
        config::PromptSource s;
        s.text = std::move(text);
        s.file = std::move(path);
        s.unconditional = unconditional;
        return s;
    };
    KINOMTL_EXPECT(config::resolve_prompt(source("\t a cat \n", {}, false)) == "a cat",
                   "a text is stripped");
    KINOMTL_EXPECT(config::resolve_prompt(source({}, file, false)) == "from file", "a file's text");
    KINOMTL_EXPECT(config::resolve_prompt(source({}, {}, true)).empty(),
                   "an unconditional run's prompt is empty");
    KINOMTL_EXPECT(config::resolve_prompt(source("  ", {}, true)).empty(),
                   "a blank text, stripped, goes with an unconditional run");
    expect_refused([&] { config::resolve_prompt(source("literal", file, false)); },
                   "a text and a file both");
    expect_refused([&] { config::resolve_prompt(source("a cat", {}, true)); },
                   "an unconditional run with a text");
    expect_refused([&] { config::resolve_prompt(source({}, file, true)); },
                   "an unconditional run with a file");
    expect_refused([&] { config::resolve_prompt(source(" \n", {}, false)); },
                   "an empty prompt of a run that is not unconditional");
    expect_refused([&] { config::resolve_prompt(source({}, {}, false)); }, "no prompt at all");
}

}  // namespace

int main() {
    return test::run("prompt_source", [] {
        test::TemporaryDirectory directory;
        check_prompt_file(directory.path);
        check_resolution(directory.path);
    });
}
