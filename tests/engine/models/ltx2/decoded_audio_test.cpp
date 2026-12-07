// The native page-to-PCM boundary: actual storage, checked shape and a retained owner.
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "engine/models/ltx2/audio_decode.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

using test::thrown;

void check_storage() {
    ltx2::DecodedAudio audio;
    KINOMTL_EXPECT(audio.data().empty(), "default empty audio has no samples");
    audio.samples = 1;
    audio.channels = 2;
    KINOMTL_EXPECT(thrown([&] { audio.view(); }).contains("does not fit"),
                   "a nonempty decoded shape cannot omit its CPU storage");
    KINOMTL_EXPECT(thrown([&] { audio.data(); }).contains("does not fit"),
                   "missing storage is refused before constructing a float span");

    audio.pages = runtime::allocate_pages(2 * sizeof(float));
    const auto allocation_bytes = audio.pages.length;
    runtime::HostBytes(audio.pages.bytes()).store<float>(0, 0.25f);
    runtime::HostBytes(audio.pages.bytes()).store<float>(1, -0.5f);
    auto samples = audio.data();
    KINOMTL_EXPECT(samples.size() == 2 && samples[0] == 0.25f && samples[1] == -0.5f,
                   "the float span preserves the PCM values and excludes page padding");
    samples[1] = 0.75f;
    KINOMTL_EXPECT(audio.view().host.load<float>(1) == 0.75f,
                   "the span and tensor share the same writable samples");

    audio.channels = 1;
    audio.samples = static_cast<std::int64_t>(allocation_bytes / sizeof(float));
    KINOMTL_EXPECT(audio.data().size() == allocation_bytes / sizeof(float),
                   "an exact-allocation PCM extent is accepted");
    ++audio.samples;
    KINOMTL_EXPECT(thrown([&] { audio.data(); }).contains("does not fit"),
                   "one sample beyond the real allocation is refused");
    audio.samples = -1;
    KINOMTL_EXPECT(thrown([&] { audio.data(); }).contains("negative"),
                   "a negative sample count is refused before constructing a span");
    audio.samples = std::numeric_limits<std::int64_t>::max();
    audio.channels = 2;
    KINOMTL_EXPECT(thrown([&] { audio.data(); }).contains("overflows"),
                   "an overflowing sample shape is refused before constructing a span");

    audio.samples = 1;
    const auto retained = audio.pages.memory;
    samples = audio.data();
    audio = {};
    KINOMTL_EXPECT(samples[0] == 0.25f && samples[1] == 0.75f,
                   "retaining the page owner keeps a writer's borrowed samples alive");
    KINOMTL_EXPECT(retained != nullptr, "the retained page owner survives the decoded record");
}

void check_moved_storage() {
    ltx2::DecodedAudio audio;
    audio.pages = runtime::allocate_pages(sizeof(float));
    audio.samples = 1;
    audio.channels = 1;
    const auto moved = std::move(audio.pages);
    KINOMTL_EXPECT(moved.bytes().size() == moved.length,
                   "the destination owns the complete moved allocation");
    KINOMTL_EXPECT(thrown([&] { audio.pages.bytes(); }).contains("absent"),
                   "moved-from pages cannot create a nonempty byte span");
    KINOMTL_EXPECT(thrown([&] { audio.data(); }).contains("absent"),
                   "moved-from decoded storage cannot create a PCM span");
}

void check_alignment() {
    const auto backing = runtime::allocate_pages(2 * sizeof(float));
    const auto unaligned = backing.bytes().subspan(1);
    ltx2::DecodedAudio audio;
    audio.pages = {std::shared_ptr<void>(backing.memory, unaligned.data()), unaligned.size()};
    audio.samples = 1;
    audio.channels = 1;
    KINOMTL_EXPECT(thrown([&] { audio.data(); }).contains("float-aligned"),
                   "a real but misaligned byte range cannot become a float span");
}

}  // namespace

int main() {
    return test::run("decoded_audio", [] {
        check_storage();
        check_moved_storage();
        check_alignment();
    });
}
