// The Hugging Face home (user_paths.hpp): HF_HOME, otherwise ~/.cache/huggingface; a path with its
// spelling kept byte for byte with only a leading ~ expanded from HOME.
#include "config/user_paths.hpp"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

#include "tests/support/harness.hpp"

namespace {

namespace fs = std::filesystem;
using namespace kinomtl;

void check_home() {
    const char* saved = std::getenv("HF_HOME");
    const std::string previous = saved != nullptr ? saved : "";
    setenv("HF_HOME", "/hf/home", 1);
    KINOMTL_EXPECT(config::default_hf_home() == "/hf/home", "HF_HOME is the Hugging Face home");
    unsetenv("HF_HOME");
    const char* home = std::getenv("HOME");
    KINOMTL_EXPECT(
        home != nullptr && config::default_hf_home() == fs::path(home) / ".cache/huggingface",
        "~/.cache/huggingface without HF_HOME");
    if (saved != nullptr) {
        setenv("HF_HOME", previous.c_str(), 1);
    }
}

// Each path's spelling with HOME=/h/u: only a leading ~ or ~/ expands; every other byte stays.
void check_expanded() {
    const char* saved = std::getenv("HOME");
    const std::string previous = saved != nullptr ? saved : "";
    setenv("HOME", "/h/u", 1);
    const std::pair<std::string_view, std::string_view> cases[] = {{"~/./a", "/h/u/./a"},
                                                                   {"./~/a", "./~/a"},
                                                                   {"a/./b/", "a/./b/"},
                                                                   {"", ""},
                                                                   {".", "."},
                                                                   {"/x/~/y", "/x/~/y"},
                                                                   {"~", "/h/u"},
                                                                   {"~/", "/h/u/"},
                                                                   {"~//a//", "/h/u//a//"},
                                                                   {"~/../a", "/h/u/../a"},
                                                                   {"a//b/./c/.", "a//b/./c/."},
                                                                   {"//a/./b", "//a/./b"},
                                                                   {"~root/a", "~root/a"},
                                                                   {"bad\xff/./x", "bad\xff/./x"}};
    for (const auto& [path, spelled] : cases) {
        const std::string got = config::expand_user(std::string(path)).string();
        KINOMTL_EXPECT(got == spelled, "'" + std::string(path) + "' is spelled '" +
                                           std::string(spelled) + "', not '" + got + "'");
    }
    unsetenv("HOME");
    KINOMTL_EXPECT(config::expand_user("~/a").native() == "~/a",
                   "without HOME a leading ~ stays as given");
    if (saved != nullptr) {
        setenv("HOME", previous.c_str(), 1);
    }
}

// A leading ~ that stays as given: ~name always; ~ and ~/ only without a nonempty HOME.
void check_kept_tilde() {
    const char* saved = std::getenv("HOME");
    const std::string previous = saved != nullptr ? saved : "";
    setenv("HOME", "/h/u", 1);
    const std::pair<std::string_view, bool> cases[] = {
        {"~root/a", true}, {"~root", true}, {"~", false}, {"~/a", false},
        {"./~a", false},   {"a/~", false},  {"", false}};
    for (const auto& [path, kept] : cases) {
        KINOMTL_EXPECT(config::keeps_leading_tilde(std::string(path)) == kept,
                       "'" + std::string(path) + (kept ? "' keeps" : "' does not keep") +
                           " its leading ~ with HOME set");
    }
    unsetenv("HOME");
    KINOMTL_EXPECT(config::keeps_leading_tilde("~") && config::keeps_leading_tilde("~/a"),
                   "without HOME, ~ and ~/ stay as given");
    setenv("HOME", "", 1);
    KINOMTL_EXPECT(config::keeps_leading_tilde("~/a"), "an empty HOME expands nothing");
    if (saved != nullptr) {
        setenv("HOME", previous.c_str(), 1);
    } else {
        unsetenv("HOME");
    }
}

}  // namespace

int main() {
    return test::run("user_paths", [] {
        check_home();
        check_expanded();
        check_kept_tilde();
    });
}
