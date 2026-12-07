// The new-file writer (runner/new_file.hpp): a new file written whole, registered with the
// leftovers host only once created and withdrawn once written; a path where anything is, a file, a
// directory or a dangling link, refused and kept as it was; and for a directory that is missing or
// is a file, the system's error text with the destination named once, its bytes visible.
#include "runner/new_file.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "kinomtl/leftovers.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

using test::file_text;

// A leftovers host that records what is registered and how much is withdrawn.
struct Recorder final : Leftovers {
    std::vector<fs::path> added;
    int withdrawn = 0;
    int add(Kind, const fs::path& path, const fs::path&) override {
        added.push_back(path);
        return static_cast<int>(added.size());
    }
    void withdraw(int) noexcept override { ++withdrawn; }
};

struct Written {
    bool ok;
    std::string message;  // what the writer printed on stderr
};

// Writes `text` to `destination` as --save-config does, its stderr going to `log` meanwhile.
Written write(const fs::path& log, const fs::path& destination, std::string_view text,
              Leftovers* leftovers = nullptr) {
    std::fflush(stderr);
    const int saved = ::dup(STDERR_FILENO);
    const int target = ::open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    ::dup2(target, STDERR_FILENO);
    ::close(target);
    const bool ok = runner::write_new_file("config save", destination, text, leftovers);
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    return {ok, file_text(log)};
}

std::string refused(const fs::path& path) {
    return "kinomtl: config save refused: output already exists: " + path.string() +
           "; choose another path or remove the existing file\n";
}

}  // namespace

int main() {
    return test::run("new_file", [] {
        const test::TemporaryDirectory logs;
        const test::TemporaryDirectory dir;
        const fs::path log = logs.path / "stderr.txt";

        const fs::path fresh = dir.path / "a.toml";
        Recorder host;
        Written w = write(log, fresh, "a = 1\n", &host);
        KINOMTL_EXPECT(w.ok && w.message.empty() && file_text(fresh) == "a = 1\n",
                       "a new file is written whole: " + w.message);
        KINOMTL_EXPECT(host.added == std::vector<fs::path>{fresh} && host.withdrawn == 1,
                       "the file is registered while it is written, then withdrawn");

        Recorder refusing;
        w = write(log, fresh, "b = 2\n", &refusing);
        KINOMTL_EXPECT(!w.ok && w.message == refused(fresh) && file_text(fresh) == "a = 1\n",
                       "a file there is refused and kept: " + w.message);
        KINOMTL_EXPECT(refusing.added.empty(), "a refused path is never registered for removal");

        w = write(log, dir.path, "c = 3\n");
        KINOMTL_EXPECT(!w.ok && w.message == refused(dir.path), "a directory is refused");

        const fs::path link = dir.path / "link.toml";
        fs::create_symlink(dir.path / "nowhere.toml", link);
        w = write(log, link, "d = 4\n");
        KINOMTL_EXPECT(!w.ok && w.message == refused(link) && fs::is_symlink(link) &&
                           !fs::exists(dir.path / "nowhere.toml"),
                       "a dangling link is refused, nothing written through it");

        const fs::path missing = dir.path / "missing" / "x.toml";
        w = write(log, missing, "e = 5\n");
        KINOMTL_EXPECT(!w.ok && w.message == "kinomtl: config save failed for " + missing.string() +
                                                 ": No such file or directory\n",
                       "a missing directory fails with its path and reason: " + w.message);

        const fs::path quoted = dir.path / "missing" / "it's.toml";
        w = write(log, quoted, "f = 6\n");
        KINOMTL_EXPECT(!w.ok && w.message == "kinomtl: config save failed for " + quoted.string() +
                                                 ": No such file or directory\n",
                       "a path holding a single quote is named once: " + w.message);

        const fs::path under_file = fresh / "x.toml";
        w = write(log, under_file, "g = 7\n");
        KINOMTL_EXPECT(!w.ok && w.message == "kinomtl: config save failed for " +
                                                 under_file.string() + ": Not a directory\n",
                       "a file as the directory fails with its path and reason: " + w.message);
    });
}
