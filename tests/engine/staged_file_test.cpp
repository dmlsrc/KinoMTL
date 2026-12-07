// Staged files published together (kinomtl/staged_file.hpp). Three of them, two files and a
// directory holding a file, move to their destinations in one call, their partials gone, and stay
// there when their objects go. When the last one's destination is taken after it was staged, the
// call throws naming it: the first two go back to their partials, nothing appears at any
// destination, the file that took the name is left alone, and every partial goes with its object.
#include "kinomtl/staged_file.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

std::string contents(const fs::path& path) {
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::vector<fs::path> entries(const fs::path& directory) {
    std::vector<fs::path> found;
    for (const fs::directory_entry& entry : fs::directory_iterator(directory)) {
        found.push_back(entry.path().filename());
    }
    return found;
}

void check_together(const fs::path& directory) {
    {
        StagedFile video(directory / "run.mp4", nullptr);
        StagedFile frames(directory / "run_exr", nullptr, StagedFile::Kind::directory);
        StagedFile notes(directory / "run.txt", nullptr);
        std::ofstream(video.temporary()) << "video";
        std::ofstream(frames.temporary() / "frame_000000.exr") << "frame";
        std::ofstream(notes.temporary()) << "notes";
        const std::array<StagedFile*, 3> files = {&video, &frames, &notes};
        StagedFile::publish_all(files);
        KINOMTL_EXPECT(contents(directory / "run.mp4") == "video" &&
                           contents(directory / "run_exr" / "frame_000000.exr") == "frame" &&
                           contents(directory / "run.txt") == "notes",
                       "every file is at its destination with what was written");
        KINOMTL_EXPECT(!fs::exists(video.temporary()) && !fs::exists(frames.temporary()) &&
                           !fs::exists(notes.temporary()),
                       "no partial is left");
    }
    KINOMTL_EXPECT(entries(directory).size() == 3,
                   "the published files stay when their objects go, and nothing else is there");
}

void check_rollback(const fs::path& directory) {
    const fs::path taken = directory / "taken.txt";
    {
        StagedFile video(directory / "taken.mp4", nullptr);
        StagedFile frames(directory / "taken_exr", nullptr, StagedFile::Kind::directory);
        StagedFile notes(taken, nullptr);
        std::ofstream(video.temporary()) << "video";
        std::ofstream(frames.temporary() / "frame_000000.exr") << "frame";
        std::ofstream(taken) << "someone else's";
        const std::array<StagedFile*, 3> files = {&video, &frames, &notes};
        test::expect_refused([&] { StagedFile::publish_all(files); },
                             "a group whose last destination was taken",
                             "taken.txt: it already exists");
        KINOMTL_EXPECT(!fs::exists(directory / "taken.mp4") && !fs::exists(directory / "taken_exr"),
                       "nothing appears at a destination");
        KINOMTL_EXPECT(contents(video.temporary()) == "video" &&
                           contents(frames.temporary() / "frame_000000.exr") == "frame",
                       "the files already moved are back in their partials");
    }
    KINOMTL_EXPECT(contents(taken) == "someone else's",
                   "the file that took the name is left alone");
    KINOMTL_EXPECT(entries(directory) == std::vector<fs::path>{"taken.txt"},
                   "every partial goes with its object");
}

}  // namespace

int main() {
    return kinomtl::test::run("staged_file", [] {
        const test::TemporaryDirectory together;
        check_together(together.path);
        const test::TemporaryDirectory rollback;
        check_rollback(rollback.path);
    });
}
