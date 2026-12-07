#include "config/user_paths.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace kinomtl::config {

std::filesystem::path expand_user(const std::filesystem::path& given) {
    const std::string& path = given.native();
    if (path != "~" && !path.starts_with("~/")) {
        return given;
    }
    const char* home = std::getenv("HOME");
    if (home != nullptr && *home != '\0') {
        return std::string(home) + path.substr(1);
    }
    return given;
}

bool keeps_leading_tilde(const std::filesystem::path& path) {
    return path.native().starts_with('~') && expand_user(path).native().starts_with('~');
}

std::filesystem::path absolute_path(const std::filesystem::path& given) {
    return given.is_absolute() ? given : std::filesystem::current_path() / given;
}

std::filesystem::path resolve_path(const std::filesystem::path& given) {
    const std::string filename = given.string();
    // The text cut at each '/', empty pieces included, pushed so that the first is popped first.
    const auto push_parts = [](std::vector<std::optional<std::string>>& stack,
                               const std::string& text) {
        std::vector<std::string> parts;
        std::size_t start = 0;
        for (std::size_t slash = text.find('/'); slash != std::string::npos;
             slash = text.find('/', start)) {
            parts.push_back(text.substr(start, slash - start));
            start = slash + 1;
        }
        parts.push_back(text.substr(start));
        stack.insert(stack.end(), parts.rbegin(), parts.rend());
        return parts.size();
    };
    std::string stripped = filename;
    while (!stripped.empty() && stripped.back() == '/') {
        stripped.pop_back();
    }
    // Unresolved parts; an empty optional marks a link resolved, the link's own path below it.
    std::vector<std::optional<std::string>> rest;
    std::size_t part_count = push_parts(rest, stripped);
    std::string path = "/";
    if (filename.empty() || filename[0] != '/') {
        char cwd[PATH_MAX];
        if (::getcwd(cwd, sizeof cwd) != nullptr) {
            path = cwd;
        }
    }
    // Each link's resolved target, or an empty optional while it is being resolved.
    std::map<std::string, std::optional<std::string>> seen;
    while (part_count > 0) {
        const std::optional<std::string> name = rest.back();
        rest.pop_back();
        if (!name) {
            seen[*rest.back()] = path;
            rest.pop_back();
            continue;
        }
        --part_count;
        if (name->empty() || *name == ".") {
            continue;
        }
        if (*name == "..") {
            path = path.substr(0, path.rfind('/'));
            if (path.empty()) {
                path = "/";
            }
            continue;
        }
        const std::string next = path == "/" ? path + *name : path + "/" + *name;
        struct stat info{};
        if (::lstat(next.c_str(), &info) != 0 || !S_ISLNK(info.st_mode)) {
            path = next;  // not a link, or not readable: kept as it is
            continue;
        }
        if (const auto found = seen.find(next); found != seen.end()) {
            path = found->second ? *found->second : next;  // a loop keeps the link
            continue;
        }
        char target[PATH_MAX];
        const ssize_t length = ::readlink(next.c_str(), target, sizeof target);
        if (length < 0) {
            path = next;
            continue;
        }
        const std::string text(target, static_cast<std::size_t>(length));
        if (!text.empty() && text[0] == '/') {
            path = "/";
        }
        seen[next] = std::nullopt;
        rest.emplace_back(next);
        rest.emplace_back(std::nullopt);
        part_count += push_parts(rest, text);
    }
    return path;
}

std::filesystem::path default_hf_home() {
    const char* home = std::getenv("HF_HOME");
    return home != nullptr && *home != '\0' ? std::filesystem::path(home)
                                            : expand_user("~/.cache/huggingface");
}

}  // namespace kinomtl::config
