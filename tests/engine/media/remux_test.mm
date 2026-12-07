// The remux (media/remux.hpp). Its video is the source's, sample for sample: every sample's bytes
// and presentation and decode times, every shown sample's duration and time after the edits, and
// the format description, track timescale, transform, display size and edits, over sources that
// VideoWriter encodes (24 frames at 24 fps, and 30 at 30000/1001 with a sound track of their own)
// and four written through AVAssetWriter (a clip turned a quarter, 29.97 counted in 30000ths,
// and two trimmed clips with frame reordering disabled and permitted). The trimmed clips keep
// stored packets the reader skips, and VideoReader and the probe show 17 frames. Its audio holds
// samples as Apple Lossless stereo at 48 kHz with the 24-bit hint, decoding within its quantization
// of what went in: half a second of it under a second of video ends there and leaves the rest
// silent, a second and a half under 1.001 s of NTSC video is cut at the video's end, and the
// source's own sound track is gone. The file appears only when finished, the probe reads it as the
// source, and the remux lets go of the samples' memory. A missing source, an audio file, an
// existing output, audio without its samples, a clip cut short, which ends once the file is begun,
// and a ProRes source, which an MP4 cannot hold, are refused, leaving nothing behind.
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/media/audio_samples.hpp"
#include "engine/media/m4a_writer.hpp"
#include "engine/media/remux.hpp"
#include "engine/media/video_probe.hpp"
#include "engine/runtime/gpu.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/frame_rate.hpp"
#include "tests/engine/media/video_fixture.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

constexpr int kRate = 48000;
constexpr int kTrimmedFrames = 24;

std::string show(CMTime time) {
    return CMTIME_IS_NUMERIC(time) ? std::format("{}/{}", time.value, time.timescale) : "none";
}

bool same(CMTime a, CMTime b) {
    return CMTIME_IS_NUMERIC(a) == CMTIME_IS_NUMERIC(b) &&
           (!CMTIME_IS_NUMERIC(a) || CMTimeCompare(a, b) == 0);
}

// Expects `output`'s video samples to be `source`'s: the same bytes at the same presentation and
// decode times, and each sample the track shows lasting as long and shown at the same time after
// the edits. A sample the edits hide, kept for the frames decoded from it, may last another time:
// AVAssetWriter gives it the gap to the next frame shown, which the trimmed clip's encoder, having
// dropped the hidden frames that nothing decodes from, did not.
void expect_same_samples(const fs::path& source, const fs::path& output) {
    const std::vector<test::StoredSample> before = test::stored_samples(source);
    const std::vector<test::StoredSample> after = test::stored_samples(output);
    std::size_t bytes = 0;
    int shown = 0;
    int hidden_retimed = 0;
    std::string difference;
    for (std::size_t i = 0; i < std::min(before.size(), after.size()) && difference.empty(); ++i) {
        const test::StoredSample& a = before[i];
        const test::StoredSample& b = after[i];
        bytes += a.bytes.size();
        shown += a.shown ? 1 : 0;
        const bool timed_alike = same(a.duration, b.duration) && same(a.output, b.output) &&
                                 same(a.output_duration, b.output_duration);
        if (a.bytes != b.bytes) {
            difference = std::format("sample {} holds {} bytes, not the source's {}", i,
                                     b.bytes.size(), a.bytes.size());
        } else if (!same(a.presentation, b.presentation) || !same(a.decode, b.decode)) {
            difference = std::format(
                "sample {} is at {}, decoded at {}, not the source's {} and {}", i,
                show(b.presentation), show(b.decode), show(a.presentation), show(a.decode));
        } else if (a.shown != b.shown || (a.shown && !timed_alike)) {
            difference = std::format(
                "sample {} lasts {} and is shown at {} for {}{}, not the source's {}, {} for {}{}",
                i, show(b.duration), show(b.output), show(b.output_duration),
                b.shown ? "" : " (hidden)", show(a.duration), show(a.output),
                show(a.output_duration), a.shown ? "" : " (hidden)");
        } else if (!timed_alike) {
            ++hidden_retimed;
            std::print("  hidden sample {} at {} lasts {}, the source's {}\n", i,
                       show(b.presentation), show(b.duration), show(a.duration));
        }
    }
    std::print("{}: {} samples, {} shown, {} bytes, as {}'s; {} hidden ones retimed\n",
               output.filename().string(), after.size(), shown, bytes, source.filename().string(),
               hidden_retimed);
    KINOMTL_EXPECT(!before.empty() && before.size() == after.size() && difference.empty(),
                   output.filename().string() + " holds " + source.filename().string() +
                       "'s video samples: " + std::to_string(after.size()) + " for " +
                       std::to_string(before.size()) + "; " + difference);
}

// Expects the first video tracks of `source` and `output` to have the same format description,
// timescale, transform, display size and edits.
void expect_same_track(const fs::path& source, const fs::path& output) {
    AVAssetTrack* a = test::load_tracks(test::open_asset(source), AVMediaTypeVideo).firstObject;
    AVAssetTrack* b = test::load_tracks(test::open_asset(output), AVMediaTypeVideo).firstObject;
    const std::string name = output.filename().string();
    KINOMTL_EXPECT(a != nil && b != nil, name + " has a video track");
    if (a == nil || b == nil) {
        return;
    }
    const auto format_a = (__bridge CMFormatDescriptionRef)a.formatDescriptions.firstObject;
    const auto format_b = (__bridge CMFormatDescriptionRef)b.formatDescriptions.firstObject;
    KINOMTL_EXPECT(b.formatDescriptions.count == 1 && CMFormatDescriptionEqual(format_a, format_b),
                   name + " keeps the source's format description");
    KINOMTL_EXPECT(a.naturalTimeScale == b.naturalTimeScale,
                   name + " counts in the source's timescale, " +
                       std::to_string(a.naturalTimeScale) + ", not " +
                       std::to_string(b.naturalTimeScale));
    KINOMTL_EXPECT(CGAffineTransformEqualToTransform(a.preferredTransform, b.preferredTransform) &&
                       CGSizeEqualToSize(a.naturalSize, b.naturalSize),
                   name + " keeps the source's transform and display size");
    std::string edits_a;
    std::string edits_b;
    for (AVAssetTrackSegment* segment in a.segments) {
        edits_a += std::format("[{} {} -> {}] ", segment.empty ? "empty" : "media",
                               show(segment.timeMapping.source.start),
                               show(segment.timeMapping.target.duration));
    }
    for (AVAssetTrackSegment* segment in b.segments) {
        edits_b += std::format("[{} {} -> {}] ", segment.empty ? "empty" : "media",
                               show(segment.timeMapping.source.start),
                               show(segment.timeMapping.target.duration));
    }
    std::print("{}: edits {}; the source's {}\n", name, edits_b, edits_a);
    // The edits' times are compared as times: the source's may count in another timescale.
    bool edits_same = a.segments.count == b.segments.count;
    for (NSUInteger i = 0; edits_same && i < a.segments.count; ++i) {
        const CMTimeMapping m = a.segments[i].timeMapping;
        const CMTimeMapping n = b.segments[i].timeMapping;
        edits_same = a.segments[i].empty == b.segments[i].empty &&
                     (a.segments[i].empty || CMTimeCompare(m.source.start, n.source.start) == 0) &&
                     CMTimeCompare(m.target.start, n.target.start) == 0 &&
                     CMTimeCompare(m.target.duration, n.target.duration) == 0;
    }
    KINOMTL_EXPECT(edits_same, name + " keeps the source's edits");
}

// The reader starts at a later keyframe even though the source stores packets from media time
// zero. Copying only what the reader returns can shift the packets and the edit in media time.
void expect_trimmed_source(const fs::path& path) {
    AVAssetTrack* track = test::load_tracks(test::open_asset(path), AVMediaTypeVideo).firstObject;
    AVAssetTrackSegment* edit = track.segments.firstObject;
    const CMTimeMapping mapping = edit.timeMapping;
    KINOMTL_EXPECT(track.segments.count == 1 && !edit.empty &&
                       same(mapping.source.start, CMTimeMake(7500, 24000)) &&
                       same(mapping.target.start, kCMTimeZero) &&
                       same(mapping.target.duration, CMTimeMake(16500, 24000)),
                   "the trimmed source shows 16500 ticks from media 7500/24000 at movie time zero");

    AVSampleCursor* cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
    KINOMTL_EXPECT(cursor != nil && same(cursor.decodeTimeStamp, kCMTimeZero),
                   "the trimmed source stores packets starting at media time zero");

    const auto packets = test::stored_samples(path);
    const CMTime first = packets.empty() ? kCMTimeInvalid : packets.front().decode;
    const CMTime partial = CMTimeMake(7000, 24000);
    KINOMTL_EXPECT(
        CMTIME_IS_NUMERIC(first) && same(packets.front().presentation, first) &&
            CMTimeCompare(first, kCMTimeZero) > 0 && CMTimeCompare(first, partial) <= 0,
        "the trimmed source first returns a packet at positive media time: " + show(first));
    const auto first_shown = std::ranges::find(packets, true, &test::StoredSample::shown);
    KINOMTL_EXPECT(first_shown != packets.end() && same(first_shown->presentation, partial) &&
                       same(first_shown->output, kCMTimeZero) &&
                       same(first_shown->output_duration, CMTimeMake(500, 24000)),
                   "the trimmed source shows the end of its packet at 7000/24000 for 500 ticks");
}

std::vector<char> packet_bytes(std::ifstream& file, AVSampleCursor* cursor) {
    const AVSampleCursorStorageRange range = cursor.currentSampleStorageRange;
    if (range.offset < 0 || range.length <= 0) {
        return {};
    }
    std::vector<char> bytes(static_cast<std::size_t>(range.length));
    file.seekg(range.offset);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        return {};
    }
    return bytes;
}

// The cursor sees the whole sample table, including packets AVAssetReader skips at an edit.
void expect_same_physical_samples(const fs::path& source, const fs::path& output) {
    AVAssetTrack* source_track =
        test::load_tracks(test::open_asset(source), AVMediaTypeVideo).firstObject;
    AVAssetTrack* output_track =
        test::load_tracks(test::open_asset(output), AVMediaTypeVideo).firstObject;
    AVSampleCursor* before = [source_track makeSampleCursorAtFirstSampleInDecodeOrder];
    AVSampleCursor* after = [output_track makeSampleCursorAtFirstSampleInDecodeOrder];
    const std::string name = output.filename().string();
    if (!KINOMTL_EXPECT(before != nil && after != nil,
                        name + " and its source have sample tables")) {
        return;
    }

    std::ifstream source_file(source, std::ios::binary);
    std::ifstream output_file(output, std::ios::binary);
    CMTime previous = kCMTimeInvalid;
    bool saw_reordering = false;
    for (int i = 0; i < kTrimmedFrames; ++i) {
        const CMTime presentation = before.presentationTimeStamp;
        saw_reordering |= CMTIME_IS_NUMERIC(previous) && CMTimeCompare(previous, presentation) > 0;
        previous = presentation;
        const auto source_bytes = packet_bytes(source_file, before);
        const auto output_bytes = packet_bytes(output_file, after);
        KINOMTL_EXPECT(!source_bytes.empty() && source_bytes == output_bytes &&
                           same(presentation, after.presentationTimeStamp) &&
                           same(before.decodeTimeStamp, after.decodeTimeStamp) &&
                           same(before.currentSampleDuration, after.currentSampleDuration),
                       std::format("{} keeps physical packet {}'s payload and timing", name, i));

        const std::int64_t expected = i + 1 < kTrimmedFrames ? 1 : 0;
        const std::int64_t a = [before stepInDecodeOrderByCount:1];
        const std::int64_t b = [after stepInDecodeOrderByCount:1];
        if (!KINOMTL_EXPECT(
                a == expected && b == expected,
                std::format("{} and its source store {} packets", name, kTrimmedFrames))) {
            return;
        }
    }
    std::print("{}: compared {} stored packets, source reordered frames: {}\n", name,
               kTrimmedFrames, saw_reordering);
}

// The output's one audio track: its time range and samples, decoded, against the `sent` samples
// of which the first `kept` frames are expected.
void expect_audio(const fs::path& output, std::span<const float> sent, std::int64_t kept) {
    AVURLAsset* asset = test::open_asset(output);
    NSArray<AVAssetTrack*>* tracks = test::load_tracks(asset, AVMediaTypeAudio);
    const std::string name = output.filename().string();
    KINOMTL_EXPECT(tracks.count == 1,
                   name + " has one audio track, not " + std::to_string(tracks.count));
    if (tracks.count != 1) {
        return;
    }
    AVAssetTrack* track = tracks.firstObject;
    const test::DecodedAudio audio = test::decode_audio(asset, track);
    const auto decoded = static_cast<std::int64_t>(audio.samples.size() / 2);
    double worst = 0.0;
    for (std::size_t i = 0; i < std::min(audio.samples.size(), sent.size()); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(audio.samples[i]) - sent[i]));
    }
    const CMTime duration = track.timeRange.duration;
    std::print("{}: audio {}, {:.0f} Hz, {} channels, flags {}, lasting {}, {} frames decoded, "
               "worst difference {:.3g}\n",
               name, audio.format == kAudioFormatAppleLossless ? "alac" : "other",
               audio.sample_rate, audio.channels, audio.flags, show(duration), decoded, worst);
    KINOMTL_EXPECT(audio.format == kAudioFormatAppleLossless && audio.sample_rate == kRate &&
                       audio.channels == 2 &&
                       audio.flags == kAppleLosslessFormatFlag_24BitSourceData,
                   name + "'s audio is Apple Lossless stereo at 48 kHz with the 24-bit hint");
    KINOMTL_EXPECT(CMTimeCompare(track.timeRange.start, kCMTimeZero) == 0 &&
                       CMTimeCompare(duration, CMTimeMake(kept, kRate)) == 0,
                   name + "'s audio lasts " + std::to_string(kept) +
                       " frames from the start, not " + show(duration));
    KINOMTL_EXPECT(audio.completed && decoded == kept, name + ": " + std::to_string(kept) +
                                                           " audio frames decode, not " +
                                                           std::to_string(decoded));
    // A 24-bit integer per sample: within half a step; a swapped channel, a sample out of place
    // or the source's own sound is off by the signal itself.
    KINOMTL_EXPECT(worst <= 1.0 / 8388608.0, name + ": a decoded sample is not the one given");
}

CMTime video_end(const fs::path& path) {
    AVAssetTrack* track = test::load_tracks(test::open_asset(path), AVMediaTypeVideo).firstObject;
    return track != nil ? CMTimeRangeGetEnd(track.timeRange) : kCMTimeInvalid;
}

// A second of video at 24 fps with half a second of audio: the audio ends there.
void check_shorter_audio(runtime::Gpu& gpu, const fs::path& dir) {
    const fs::path source = dir / "film.mp4";
    const fs::path output = dir / "film_sound.mp4";
    test::write_video(gpu, source, 24, 128, 64, {24, 1});
    media::AudioSamples audio = test::stereo_sines(24000, 440, 0.5, 660, -0.25);
    const std::vector<float> sent(audio.data.begin(), audio.data.end());
    std::weak_ptr<const void> watch = audio.owner;
    media::remux_with_audio(source, output, nullptr, audio);
    audio = {};
    // AVFoundation lets go of its sample buffers soon after the file finishes.
    for (int wait = 0; wait < 100 && !watch.expired(); ++wait) {
        @autoreleasepool {
            usleep(10000);
        }
    }
    KINOMTL_EXPECT(watch.expired(), "the remux still holds the samples after finishing");
    const std::vector<fs::path> left = {"film.mp4", "film_sound.mp4"};
    KINOMTL_EXPECT(test::entries(dir) == left,
                   "the source and the output alone are left, the partial gone");
    expect_same_samples(source, output);
    expect_same_track(source, output);
    expect_audio(output, sent, 24000);
    KINOMTL_EXPECT(
        CMTimeCompare(video_end(output), CMTimeMake(1, 1)) == 0,
        "the video lasts its second, the audio's end silent: " + show(video_end(output)));
    const media::VideoInfo info = media::probe_video(output);
    KINOMTL_EXPECT(info.frames == 24 && info.rate.numerator == 24 && info.rate.denominator == 1 &&
                       info.width == 128 && info.height == 64,
                   "the output probes as the source");
}

// 30 frames at 30000/1001, 1.001 s, with a sound track of their own, under 1.5 s of new audio:
// the new audio alone, cut at the video's end.
void check_longer_audio(runtime::Gpu& gpu, const fs::path& dir) {
    const fs::path source = dir / "ntsc.mp4";
    const fs::path output = dir / "ntsc_sound.mp4";
    const media::AudioSamples own = test::stereo_sines(57600, 220, 0.4, 330, 0.3);
    test::write_video(gpu, source, 30, 96, 64, {30000, 1001}, &own);
    const media::AudioSamples audio = test::stereo_sines(72000, 440, 0.5, 660, -0.25);
    media::remux_with_audio(source, output, nullptr, audio);
    expect_same_samples(source, output);
    expect_same_track(source, output);
    // 1.001 s of 48 kHz.
    expect_audio(output, audio.data, 48048);
    KINOMTL_EXPECT(CMTimeCompare(video_end(output), CMTimeMake(1001, 1000)) == 0,
                   "the NTSC video lasts its 1.001 s: " + show(video_end(output)));
}

// The edit starts halfway through frame 7. The variant without reordering sets a keyframe
// interval of at most five frames, putting the first returned packet past the sample-table start.
void check_trimmed_clip(runtime::Gpu& gpu, const fs::path& dir, const media::AudioSamples& audio,
                        bool allow_reordering) {
    test::Clip trimmed = test::even_clip(24000, 1000, kTrimmedFrames);
    trimmed.start = 7500;
    trimmed.compression = allow_reordering
                              ? @{AVVideoAllowFrameReorderingKey : @YES}
                              : @{
                                    AVVideoMaxKeyFrameIntervalKey : @5,
                                    AVVideoAllowFrameReorderingKey : @NO,
                                };
    const std::string name = allow_reordering ? "trimmed_reordering_allowed" : "trimmed";
    const fs::path source = dir / (name + ".mp4");
    const fs::path output = dir / (name + "_sound.mp4");
    const std::string problem = test::write_clip(source, trimmed);
    if (!KINOMTL_EXPECT(problem.empty(), name + " is written: " + problem)) {
        return;
    }
    if (!allow_reordering) {
        expect_trimmed_source(source);
    }
    media::remux_with_audio(source, output, nullptr, audio);
    expect_same_samples(source, output);
    expect_same_track(source, output);
    expect_same_physical_samples(source, output);
    expect_audio(output, audio.data, 4800);
    const test::ReadFrames read = test::read_frames(gpu, output);
    const media::VideoInfo info = media::probe_video(output);
    std::print("{}: VideoReader {} frames, the probe {}\n", output.filename().string(), read.count,
               info.frames);
    KINOMTL_EXPECT(read.count == 17 && info.frames == 17, name + " shows the source's 17 frames");
    KINOMTL_EXPECT(CMTimeCompare(video_end(output), CMTimeMake(16500, 24000)) == 0,
                   name + " lasts the edit's 16500/24000 s");
}

// A clip turned a quarter keeps its transform, one in 30000ths keeps its timescale and exact end,
// and two clips trimmed halfway through a frame keep their edits and their hidden packets.
void check_clips(runtime::Gpu& gpu, const fs::path& dir) {
    test::Clip turned = test::even_clip(24000, 1000, 3);
    turned.transform = CGAffineTransformMake(0, 1, -1, 0, 32, 0);
    const std::string turned_problem = test::write_clip(dir / "turned.mp4", turned);
    KINOMTL_EXPECT(turned_problem.empty(), "the turned clip is written: " + turned_problem);
    const media::AudioSamples audio = test::stereo_sines(4800, 440, 0.5, 660, -0.25);
    media::remux_with_audio(dir / "turned.mp4", dir / "turned_sound.mp4", nullptr, audio);
    expect_same_samples(dir / "turned.mp4", dir / "turned_sound.mp4");
    expect_same_track(dir / "turned.mp4", dir / "turned_sound.mp4");
    const test::ReadFrames turned_read = test::read_frames(gpu, dir / "turned_sound.mp4");
    KINOMTL_EXPECT(turned_read.count == 3 && turned_read.width == 32 && turned_read.height == 64,
                   "the turned output reads as 3 frames 32 wide and 64 high");

    // 29.97 counted in 30000ths, as many files count it: 24 frames of 1001 ticks, which no
    // timescale of the writer's own choosing need hold.
    const std::string ntsc_problem =
        test::write_clip(dir / "ntsc30000.mp4", test::even_clip(30000, 1001, 24));
    KINOMTL_EXPECT(ntsc_problem.empty(), "the 30000ths clip is written: " + ntsc_problem);
    media::remux_with_audio(dir / "ntsc30000.mp4", dir / "ntsc30000_sound.mp4", nullptr, audio);
    expect_same_samples(dir / "ntsc30000.mp4", dir / "ntsc30000_sound.mp4");
    expect_same_track(dir / "ntsc30000.mp4", dir / "ntsc30000_sound.mp4");
    KINOMTL_EXPECT(
        CMTimeCompare(video_end(dir / "ntsc30000_sound.mp4"), CMTimeMake(24024, 30000)) == 0,
        "the 30000ths output's video lasts its 24024/30000 s: " +
            show(video_end(dir / "ntsc30000_sound.mp4")));

    check_trimmed_clip(gpu, dir, audio, false);
    check_trimmed_clip(gpu, dir, audio, true);
}

// Expects `dir` to hold `before`, naming what else is there.
void expect_left(const fs::path& dir, const std::vector<fs::path>& before,
                 const std::string& what) {
    const std::vector<fs::path> after = test::entries(dir);
    std::string added;
    for (const fs::path& name : after) {
        if (std::find(before.begin(), before.end(), name) == before.end()) {
            added += " " + name.string();
        }
    }
    KINOMTL_EXPECT(after == before, what + " left something behind:" + added);
}

void check_refusals(const fs::path& dir) {
    const media::AudioSamples audio = test::stereo_sines(4800, 440, 0.5, 660, -0.25);
    const fs::path source = dir / "film.mp4";

    const fs::path missing = dir / "missing.mp4";
    auto before = test::entries(dir);
    test::expect_refused(
        [&] { media::remux_with_audio(missing, dir / "from_missing.mp4", nullptr, audio); },
        "a missing source", "the video " + missing.string() + " is not a file");
    expect_left(dir, before, "a remux of a missing source");
    const fs::path sound = dir / "sound.m4a";
    media::write_m4a(sound, nullptr, audio);
    before = test::entries(dir);
    test::expect_refused(
        [&] { media::remux_with_audio(sound, dir / "from_sound.mp4", nullptr, audio); },
        "an audio file as the source", "the video " + sound.string() + ": it has no video track");
    expect_left(dir, before, "a remux of an audio file");

    const fs::path existing = dir / "existing.mp4";
    std::ofstream(existing) << "not a video";
    before = test::entries(dir);
    test::expect_refused([&] { media::remux_with_audio(source, existing, nullptr, audio); },
                         "an existing output", "already exists");
    std::ifstream contents(existing);
    std::string text;
    std::getline(contents, text);
    KINOMTL_EXPECT(text == "not a video", "the existing output was changed");
    expect_left(dir, before, "a remux to an existing output");

    const auto memory = std::make_shared<std::vector<float>>(64, 0.25f);
    const media::AudioSamples incomplete{memory, std::span(*memory).first(memory->size() - 1), 32,
                                         2, kRate};
    test::expect_refused(
        [&] { media::remux_with_audio(source, dir / "incomplete.mp4", nullptr, incomplete); },
        "audio missing its last sample", "the audio track has no samples");
    expect_left(dir, before, "a remux of audio missing its last sample");

    // A clip cut short ends early once the writer has begun the file: its partial goes.
    // AVAssetReader either fails partway through or reads to where the file ends without an error.
    test::Clip whole = test::even_clip(24000, 1000, 24);
    whole.index_first = true;
    const fs::path cut = dir / "cut.mp4";
    const std::string cut_problem = test::write_clip(cut, whole);
    KINOMTL_EXPECT(cut_problem.empty() && test::cut_short(cut),
                   "the clip is written with its index first and cut short: " + cut_problem);
    before = test::entries(dir);
    const std::string cut_refusal =
        test::thrown([&] { media::remux_with_audio(cut, dir / "from_cut.mp4", nullptr, audio); });
    std::print("a clip cut short: {}\n", cut_refusal);
    KINOMTL_EXPECT(cut_refusal.starts_with((dir / "from_cut.mp4").string() + ": the video " +
                                           cut.string() + ": ") &&
                       (cut_refusal.contains("the file is cut short") ||
                        cut_refusal.contains("reading its samples failed")),
                   "a clip cut short is refused as such: " + cut_refusal);
    expect_left(dir, before, "a remux of a clip cut short");

    // An MP4 cannot hold ProRes: the writer refuses the track once the partial is staged, and the
    // partial goes.
    test::Clip prores = test::even_clip(24000, 1000, 3);
    prores.codec = AVVideoCodecTypeAppleProRes422;
    prores.type = AVFileTypeQuickTimeMovie;
    const std::string prores_problem = test::write_clip(dir / "prores.mov", prores);
    KINOMTL_EXPECT(prores_problem.empty(), "the ProRes clip is written: " + prores_problem);
    before = test::entries(dir);
    test::expect_refused(
        [&] { media::remux_with_audio(dir / "prores.mov", dir / "prores.mp4", nullptr, audio); },
        "a ProRes source", "AVAssetWriter cannot take its video, 'apcn', in an MP4");
    expect_left(dir, before, "a remux of a ProRes source");
}

}  // namespace

int main() {
    return test::run("remux", [] {
        const test::TemporaryDirectory dir;
        runtime::Gpu gpu;
        @autoreleasepool {
            check_shorter_audio(gpu, dir.path);
            check_longer_audio(gpu, dir.path);
            check_clips(gpu, dir.path);
            check_refusals(dir.path);
        }
    });
}
