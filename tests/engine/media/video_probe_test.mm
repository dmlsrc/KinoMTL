// The video probe (media/video_probe.hpp). Clips that VideoWriter encodes give back the frames,
// rate and size written: 24 frames at 24 fps; 24 at 30000/1001 beside a sound track of their own,
// whose times VideoWriter rounds to 24000ths, frames of 800 and 801 ticks over 19219 in all, a
// nominal rate 0.006% above 29.97; and 13 at 25/2, a constant rate that is no standard one. Clips
// written straight through AVAssetWriter cover the rest of the rule and the track's edits and
// orientation: 30 fps in 600ths with one frame held three times as long reads as its exact mean
// rate, 360/13; a clip whose session starts halfway through its eighth frame, as a trimmed file
// does, counts the 17 frames its edit shows of the 21 samples it stores; and a 64x32 clip turned a
// quarter reads 32 wide and 64 high. Each count and size is what VideoReader returns for the file.
// A missing file, a folder, an audio file, a file that is not a video and a clip cut short inside
// its media data are refused by message.
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>

#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <string>

#include "engine/media/audio_samples.hpp"
#include "engine/media/m4a_writer.hpp"
#include "engine/media/video_probe.hpp"
#include "engine/runtime/gpu.hpp"
#include "kinomtl/frame_rate.hpp"
#include "tests/engine/media/video_fixture.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

std::string describe(const media::VideoInfo& info) {
    return std::format("{} frames at {}/{}, {}x{}", info.frames, info.rate.numerator,
                       info.rate.denominator, info.width, info.height);
}

// Probes `path` and expects `frames`, `rate` and `width` x `height`, and VideoReader's frames and
// size to agree.
void expect_probe(runtime::Gpu& gpu, const fs::path& path, std::int64_t frames, FrameRate rate,
                  std::int64_t width, std::int64_t height) {
    const media::VideoInfo info = media::probe_video(path);
    const test::ReadFrames read = test::read_frames(gpu, path);
    std::print("{}: {}; VideoReader {} frames of {}x{}\n", path.filename().string(), describe(info),
               read.count, read.width, read.height);
    KINOMTL_EXPECT(info.frames == frames && info.rate.numerator == rate.numerator &&
                       info.rate.denominator == rate.denominator && info.width == width &&
                       info.height == height,
                   path.filename().string() + " probes as " + describe(info) + ", not " +
                       describe({frames, rate, width, height}));
    KINOMTL_EXPECT(
        read.count == info.frames && read.width == info.width && read.height == info.height,
        path.filename().string() + ": VideoReader returns " + std::to_string(read.count) +
            " frames of " + std::to_string(read.width) + "x" + std::to_string(read.height) +
            ", the probe " + describe(info));
}

void check_written(runtime::Gpu& gpu, const fs::path& dir) {
    test::write_video(gpu, dir / "film.mp4", 24, 128, 64, {24, 1});
    expect_probe(gpu, dir / "film.mp4", 24, {24, 1}, 128, 64);

    const media::AudioSamples sound = test::stereo_sines(52800, 220, 0.4, 330, 0.3);
    test::write_video(gpu, dir / "ntsc.mp4", 24, 96, 64, {30000, 1001}, &sound);
    expect_probe(gpu, dir / "ntsc.mp4", 24, {30000, 1001}, 96, 64);

    test::write_video(gpu, dir / "half.mp4", 13, 64, 64, {25, 2});
    expect_probe(gpu, dir / "half.mp4", 13, {25, 2}, 64, 64);
}

void check_clips(runtime::Gpu& gpu, const fs::path& dir) {
    // 30 fps in 600ths, frame 10 held for 60 ticks: 24 frames over 520 ticks.
    test::Clip variable = test::even_clip(600, 20, 24);
    for (std::size_t i = 11; i < variable.ticks.size(); ++i) {
        variable.ticks[i] += 40;
    }
    variable.end += 40;
    const std::string variable_problem = test::write_clip(dir / "variable.mp4", variable);
    KINOMTL_EXPECT(variable_problem.empty(), "the variable clip is written: " + variable_problem);
    expect_probe(gpu, dir / "variable.mp4", 24, {360, 13}, 64, 32);

    // 24 frames at 24 fps, the session from 7500/24000: the edit hides frames 0 to 6 and the
    // first half of frame 7, and the writer keeps the hidden ones that later frames decode from.
    test::Clip trimmed = test::even_clip(24000, 1000, 24);
    trimmed.start = 7500;
    const std::string trimmed_problem = test::write_clip(dir / "trimmed.mp4", trimmed);
    KINOMTL_EXPECT(trimmed_problem.empty(), "the trimmed clip is written: " + trimmed_problem);
    const std::size_t stored = test::stored_samples(dir / "trimmed.mp4").size();
    std::print("trimmed.mp4 stores {} samples\n", stored);
    KINOMTL_EXPECT(stored > 17, "the trimmed clip stores samples its edit hides");
    expect_probe(gpu, dir / "trimmed.mp4", 17, {24, 1}, 64, 32);

    // Turned a quarter clockwise, as a phone records portrait video.
    test::Clip turned = test::even_clip(24000, 1000, 3);
    turned.transform = CGAffineTransformMake(0, 1, -1, 0, 32, 0);
    const std::string turned_problem = test::write_clip(dir / "turned.mp4", turned);
    KINOMTL_EXPECT(turned_problem.empty(), "the turned clip is written: " + turned_problem);
    expect_probe(gpu, dir / "turned.mp4", 3, {24, 1}, 32, 64);
}

void check_refusals(const fs::path& dir) {
    // AVAssetReader either fails partway through a file cut short or reads to where it ends
    // without an error.
    test::Clip whole = test::even_clip(24000, 1000, 24);
    whole.index_first = true;
    const fs::path cut = dir / "cut.mp4";
    const std::string cut_problem = test::write_clip(cut, whole);
    KINOMTL_EXPECT(cut_problem.empty() && test::cut_short(cut),
                   "the clip is written with its index first and cut short: " + cut_problem);
    const std::string cut_refusal = test::thrown([&] { media::probe_video(cut); });
    std::print("a clip cut short: {}\n", cut_refusal);
    KINOMTL_EXPECT(cut_refusal.starts_with("the video " + cut.string() + ": ") &&
                       (cut_refusal.contains("the file is cut short") ||
                        cut_refusal.contains("reading its samples failed")),
                   "a clip cut short is refused as such: " + cut_refusal);

    const fs::path missing = dir / "missing.mp4";
    test::expect_refused([&] { media::probe_video(missing); }, "a missing file",
                         "the video " + missing.string() + " is not a file");
    test::expect_refused([&] { media::probe_video(dir); }, "a folder",
                         "the video " + dir.string() + " is not a file");
    const fs::path sound = dir / "sound.m4a";
    media::write_m4a(sound, nullptr, test::stereo_sines(4800, 440, 0.5, 660, 0.25));
    test::expect_refused([&] { media::probe_video(sound); }, "an audio file",
                         "the video " + sound.string() + ": it has no video track");
    const fs::path text = dir / "text.mp4";
    std::ofstream(text) << "not a video\n";
    test::expect_refused([&] { media::probe_video(text); }, "a file that is not a video",
                         "the video " + text.string() + ": ");
}

}  // namespace

int main() {
    return test::run("video_probe", [] {
        const test::TemporaryDirectory dir;
        runtime::Gpu gpu;
        @autoreleasepool {
            check_written(gpu, dir.path);
            check_clips(gpu, dir.path);
            check_refusals(dir.path);
        }
    });
}
