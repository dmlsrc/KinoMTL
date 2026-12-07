// The onset repair: a loud first 50 ms followed by near silence from 100 to 250 ms is the click,
// and its first 120 ms are zeroed, sample count kept; a loud start that sustains, one followed by
// sound, a clip too short to judge, a silent one and a click that cancels in the channels' mean are
// not; off leaves the samples alone, and a duration always zeroes that long. The --audio-onset-trim
// grammar, trimmed of ASCII's spaces, and what it refuses.
#include "engine/audio/onset.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/onset.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

constexpr int kRate = 48000;

// Stereo: `click` of amplitude 0.9 for 20 ms at the start, then a 1e-4 hiss, then from 300 ms on
// (or, with `follow`, at once) a 0.1 tone; `sustain` keeps 0.9 throughout; the right channel is
// the left times `right`.
std::vector<float> clip(double seconds, bool click, bool sustain, double right = 1.0,
                        bool follow = false) {
    const auto frames = static_cast<std::int64_t>(seconds * kRate);
    std::vector<float> samples(static_cast<std::size_t>(frames * 2));
    for (std::int64_t s = 0; s < frames; ++s) {
        const double t = static_cast<double>(s) / kRate;
        double value = 1e-4 * std::sin(2 * std::numbers::pi * 3001 * t);
        if (sustain || (click && t < 0.02)) {
            value = 0.9 * std::sin(2 * std::numbers::pi * 997 * t);
        } else if (t >= 0.3 || follow) {
            value = 0.1 * std::sin(2 * std::numbers::pi * 440 * t);
        }
        samples[static_cast<std::size_t>(s * 2)] = static_cast<float>(value);
        samples[static_cast<std::size_t>(s * 2 + 1)] = static_cast<float>(value * right);
    }
    return samples;
}

std::int64_t frames_of(const std::vector<float>& samples) {
    return static_cast<std::int64_t>(samples.size() / 2);
}

bool zero_until(const std::vector<float>& samples, std::int64_t frames) {
    for (std::int64_t i = 0; i < frames * 2; ++i) {
        if (samples[static_cast<std::size_t>(i)] != 0.0f) {
            return false;
        }
    }
    return true;
}

bool same_from(const std::vector<float>& a, const std::vector<float>& b, std::int64_t frame) {
    for (std::size_t i = static_cast<std::size_t>(frame * 2); i < a.size(); ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return a.size() == b.size();
}

void check_repair() {
    // The click: detected, 5760 frames (120 ms) zeroed, the rest untouched.
    const std::vector<float> clicked = clip(1.0, true, false);
    KINOMTL_EXPECT(audio::detect_onset_spike(clicked, frames_of(clicked), 2, kRate),
                   "a click followed by silence is not detected");
    std::vector<float> repaired = clicked;
    const OnsetResult result =
        audio::repair_onset(repaired, frames_of(repaired), 2, kRate, OnsetTrim{});
    std::print("click: detected {:d}, applied {:d}, zeroed {:d} frames\n", result.detected,
               result.applied, static_cast<long long>(result.zeroed));
    KINOMTL_EXPECT(result.detected && result.applied && result.zeroed == 5760,
                   "the click's first 120 ms were not zeroed");
    KINOMTL_EXPECT(zero_until(repaired, 5760) && repaired[5760 * 2] == clicked[5760 * 2] &&
                       same_from(repaired, clicked, 5760),
                   "the repair changed more than the first 120 ms, or the sample count");

    // A loud start that sustains is speech, not a click.
    const std::vector<float> sustained = clip(1.0, true, true);
    KINOMTL_EXPECT(!audio::detect_onset_spike(sustained, frames_of(sustained), 2, kRate),
                   "a sustained loud start was taken for a click");
    // A loud start followed at once by sound is quieter than its start, but not silent.
    const std::vector<float> followed = clip(1.0, true, false, 1.0, true);
    KINOMTL_EXPECT(!audio::detect_onset_spike(followed, frames_of(followed), 2, kRate),
                   "a loud start followed by sound was taken for a click");
    // Too short to have the silence window; silent; cancelling in the mean.
    const std::vector<float> short_clip = clip(0.2, true, false);
    KINOMTL_EXPECT(!audio::detect_onset_spike(short_clip, frames_of(short_clip), 2, kRate),
                   "a clip shorter than 250 ms was judged");
    const std::vector<float> silent(static_cast<std::size_t>(kRate * 2), 0.0f);
    KINOMTL_EXPECT(!audio::detect_onset_spike(silent, kRate, 2, kRate),
                   "a silent clip was judged a click");
    const std::vector<float> cancelling = clip(1.0, true, false, -1.0);
    KINOMTL_EXPECT(!audio::detect_onset_spike(cancelling, frames_of(cancelling), 2, kRate),
                   "the detector does not judge the channels' mean");

    // Off: nothing. A duration: always that long, the verdict still reported.
    std::vector<float> untouched = clicked;
    const OnsetResult off =
        audio::repair_onset(untouched, frames_of(untouched), 2, kRate, OnsetTrim::parse("off"));
    KINOMTL_EXPECT(!off.applied && untouched == clicked, "off changed the samples");
    std::vector<float> forced = sustained;
    const OnsetResult thirty =
        audio::repair_onset(forced, frames_of(forced), 2, kRate, OnsetTrim::parse("30"));
    KINOMTL_EXPECT(thirty.applied && !thirty.detected && thirty.zeroed == 1440 &&
                       zero_until(forced, 1440) && same_from(forced, sustained, 1440),
                   "a 30 ms trim did not zero exactly 30 ms");
}

void check_short_view() {
    KINOMTL_EXPECT(!audio::detect_onset_spike({}, 0, 1, 1),
                   "an empty clip at one sample per second needs no RMS window");
    const OnsetResult empty = audio::repair_onset({}, 0, 1, 1, OnsetTrim{});
    KINOMTL_EXPECT(!empty.detected && !empty.applied && empty.zeroed == 0,
                   "an empty clip at one sample per second needs no repair");
    std::array<float, 1> one_sample{0.25f};
    KINOMTL_EXPECT(!audio::detect_onset_spike(one_sample, 1, 1, 2),
                   "a rounded empty silence window needs no RMS read");
    const OnsetResult short_clip = audio::repair_onset(one_sample, 1, 1, 2, OnsetTrim{});
    KINOMTL_EXPECT(!short_clip.detected && !short_clip.applied && short_clip.zeroed == 0 &&
                       one_sample[0] == 0.25f,
                   "a rounded empty silence window leaves the sample intact");

    std::array<float, 8> samples{0.25f, -0.5f, 0.75f, -1.0f, 0.5f, -0.25f, 1.0f, -0.75f};
    const auto before = samples;
    const auto short_view = std::span(samples).first(samples.size() - 1);
    try {
        audio::detect_onset_spike(short_view, 4, 2, kRate);
        KINOMTL_EXPECT(false, "the detector accepted a span missing the last channel sample");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("sample span") != std::string::npos,
                       "the detector names the incomplete sample span");
    }
    try {
        audio::repair_onset(short_view, 4, 2, kRate, OnsetTrim{});
        KINOMTL_EXPECT(false, "the repair accepted a span missing the last channel sample");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("sample span") != std::string::npos,
                       "the repair names the incomplete sample span");
    }
    KINOMTL_EXPECT(samples == before, "rejecting an incomplete span changed the samples");
    const OnsetResult off = audio::repair_onset(short_view, 4, 2, kRate, OnsetTrim::parse("off"));
    KINOMTL_EXPECT(!off.applied && samples == before, "off remains a no-op for an incomplete span");
}

void check_grammar() {
    KINOMTL_EXPECT(OnsetTrim::parse("auto").mode == OnsetTrim::Mode::automatic &&
                       OnsetTrim::parse("AUTO").trim_ms == 120.0,
                   "auto is detect-then-trim 120 ms");
    KINOMTL_EXPECT(OnsetTrim::parse("off").mode == OnsetTrim::Mode::off &&
                       OnsetTrim::parse("none").mode == OnsetTrim::Mode::off &&
                       OnsetTrim::parse("0").mode == OnsetTrim::Mode::off,
                   "off, none and 0 are off");
    const OnsetTrim forced = OnsetTrim::parse("85.5");
    KINOMTL_EXPECT(forced.mode == OnsetTrim::Mode::forced && forced.trim_ms == 85.5,
                   "a duration always trims that long");
    KINOMTL_EXPECT(OnsetTrim::parse(" 120\t").trim_ms == 120.0 &&
                       OnsetTrim::parse("\nOff ").mode == OnsetTrim::Mode::off,
                   "ASCII's spaces and line breaks are trimmed");
    for (const char* bad : {"-1", "abc", "12ms", "nan", "", "1_20", "+120",
                            "\xe3\x80\x80"
                            "120",
                            "off\xc2\x85"}) {
        try {
            OnsetTrim::parse(bad);
            KINOMTL_EXPECT(false, std::string("the onset trim accepted '") + bad + "'");
        } catch (const Error&) {
        }
    }
}

}  // namespace

int main() {
    return kinomtl::test::run("onset", [] {
        check_repair();
        check_short_view();
        check_grammar();
    });
}
