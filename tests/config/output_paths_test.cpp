// A run's output names (output_paths.hpp): the generated stem PREFIX_YYYYMMDD_HHMMSS in local time,
// the prefix cleaned (letters and numbers by Unicode's categories, marks and bytes that are not
// UTF-8 replaced, the ends stripped, an empty result named kinomtl), a leading ~ expanded; the
// MP4's extension; every sidecar's name beside it; the reservation marker, its text and mode, made
// once, refused twice and removed with its owner; and a run's reservation: an exact output, its "."
// segments and repeated slashes kept, refused when any bundle file or its reservation exists,
// its directory made; a generated one moved on to _2, _3 and on past the same conflicts, broken
// links included. A frame directory and a frames file count only for a run that writes them. A
// suffix follows the prefix, the default or a given one.
#include "config/output_paths.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

using test::expect_refused;

using test::fixed_local_time;

using test::file_text;
using test::touch;

void check_names() {
    const std::time_t t = fixed_local_time();
    const auto name = [&](const char* prefix) {
        return config::timestamped_output_base("out", prefix, t).filename().string();
    };
    KINOMTL_EXPECT(config::timestamped_output_base("out/runs", "clip", t) ==
                       fs::path("out/runs/clip_20261024_140211"),
                   "the stem: the directory, the prefix and the local time");
    KINOMTL_EXPECT(name("a b/c") == "a_b_c_20261024_140211",
                   "a space and a slash become underscores");
    KINOMTL_EXPECT(name("ltx2-distilled.v1_x") == "ltx2-distilled.v1_x_20261024_140211",
                   "letters, digits, '-', '_' and '.' are kept");
    KINOMTL_EXPECT(name("  ._clip._\t") == "clip_20261024_140211",
                   "whitespace, '.' and '_' are stripped from both ends");
    KINOMTL_EXPECT(name("caf\xc3\xa9 \xc2\xb2") == "caf\xc3\xa9_\xc2\xb2_20261024_140211",
                   "a Unicode letter and a number are kept");
    KINOMTL_EXPECT(name("x\xcc\x81y") == "x_y_20261024_140211", "a combining mark is replaced");
    KINOMTL_EXPECT(name("a\xff\xe2\x82z") == "a___z_20261024_140211",
                   "each byte that is not UTF-8 is replaced");
    KINOMTL_EXPECT(
        name("") == "kinomtl_20261024_140211" && name(" .. _ ") == "kinomtl_20261024_140211",
        "a prefix that cleans to nothing is kinomtl");
    const char* home = std::getenv("HOME");
    KINOMTL_EXPECT(home != nullptr && config::timestamped_output_base("~/out", "clip", t) ==
                                          fs::path(home) / "out/clip_20261024_140211",
                   "a leading ~ of the directory is the home folder");

    KINOMTL_EXPECT(config::normalized_video_path("a/clip.mp4") == "a/clip.mp4" &&
                       config::normalized_video_path("clip.MP4") == "clip.MP4" &&
                       config::normalized_video_path("clip.mov") == "clip.mp4" &&
                       config::normalized_video_path("clip") == "clip.mp4" &&
                       config::normalized_video_path("clip.v2.mov") == "clip.v2.mp4",
                   ".mp4 in any case stays, another extension is replaced, none gets one");
    expect_refused([] { config::normalized_video_path("runs/"); }, "an output that names no file");

    const config::OutputBundle b = config::output_bundle("/runs/day/clip_01.mov");
    const auto beside = [](const char* suffix) {
        return "/runs/day/clip_01" + std::string(suffix);
    };
    KINOMTL_EXPECT(
        b.video == beside(".mp4") && b.stage1_latents == beside("_stage1.safetensors") &&
            b.final_latents == beside(".safetensors") &&
            b.text_conditioning == beside("_text.safetensors") &&
            b.stage1_conditioning == beside("_stage1_conditioning.safetensors") &&
            b.stage2_conditioning == beside("_stage2_conditioning.safetensors") &&
            b.run_log == beside("_run.json") && b.console_log == beside("_console.log") &&
            b.effective_config == beside("_config.toml") && b.audio_waveform == beside(".wav") &&
            b.original_video == beside("_orig.mp4") && b.vae_frames == beside("_vae_frames") &&
            b.frames == beside("_frames.safetensors") && b.exr_frames == beside("_exr") &&
            b.heic_frames == beside("_heic") && b.intermediates == beside("_intermediates"),
        "the names beside /runs/day/clip_01.mp4");
    KINOMTL_EXPECT(config::output_bundle("clip.mov").final_latents == "clip.safetensors",
                   "a bundle in the working directory");
    KINOMTL_EXPECT(
        config::reservation_marker("/runs/clip.mp4") == "/runs/clip.mp4.kinomtl-reservation",
        "the marker is in sight beside its target");
}

void check_reservation(const fs::path& directory) {
    const fs::path target = directory / "clip.mp4";
    const fs::path marker = config::reservation_marker(target);
    {
        config::OutputReservation reservation(target, nullptr);
        struct stat info{};
        KINOMTL_EXPECT(
            reservation.marker() == marker && ::stat(marker.c_str(), &info) == 0 &&
                (info.st_mode & 0777) == 0600 &&
                file_text(marker) == "pid=" + std::to_string(getpid()) + "\ntarget=clip.mp4\n",
            "the marker: mode 600, the process and the target's name");
        expect_refused([&] { config::OutputReservation again(target, nullptr); },
                       "a second reservation");
        KINOMTL_EXPECT(!config::OutputReservation::try_reserve(target, nullptr),
                       "try_reserve of a held target");
        config::OutputReservation moved = std::move(reservation);
        KINOMTL_EXPECT(
            moved.marker() == marker && reservation.marker().empty() && fs::exists(marker),
            "a move hands the marker over");
    }
    KINOMTL_EXPECT(!fs::exists(marker), "the marker goes with its owner");
    std::optional<config::OutputReservation> taken =
        config::OutputReservation::try_reserve(target, nullptr);
    KINOMTL_EXPECT(taken && fs::exists(marker), "try_reserve of a free target");
    taken->release();
    KINOMTL_EXPECT(!fs::exists(marker), "release removes the marker");
}

void check_exact(const fs::path& directory) {
    const fs::path video = directory / "exact" / "clip.mov";
    {
        const config::ReservedOutput out =
            config::reserve_output({.output = video}, fixed_local_time(), nullptr);
        KINOMTL_EXPECT(out.bundle.video == directory / "exact" / "clip.mp4" &&
                           fs::is_directory(directory / "exact") &&
                           fs::exists(config::reservation_marker(out.bundle.video)),
                       "an exact output: its MP4 reserved, its directory made");
        expect_refused(
            [&] { config::reserve_output({.output = video}, fixed_local_time(), nullptr); },
            "an exact output another run has reserved");
    }
    touch(directory / "exact" / "clip.mp4");
    expect_refused([&] { config::reserve_output({.output = video}, fixed_local_time(), nullptr); },
                   "an exact output whose MP4 exists");
    fs::create_directory(directory / "exact" / "other_vae_frames");
    expect_refused(
        [&] {
            config::reserve_output(
                {.output = directory / "exact" / "other.mp4", .vae_frames = true},
                fixed_local_time(), nullptr);
        },
        "an exact output whose frame directory exists, for a run that writes it");
    const config::ReservedOutput other = config::reserve_output(
        {.output = directory / "exact" / "other.mp4"}, fixed_local_time(), nullptr);
    KINOMTL_EXPECT(other.bundle.video == directory / "exact" / "other.mp4",
                   "the frame directory does not count for a run that does not write it");
    const fs::path preview = directory / "exact" / "preview.mp4";
    fs::create_directory(directory / "exact" / "preview_intermediates");
    expect_refused(
        [&] {
            config::reserve_output({.output = preview, .intermediates = true}, fixed_local_time(),
                                   nullptr);
        },
        "a run that would overwrite an existing intermediate directory");
    KINOMTL_EXPECT(
        config::reserve_output({.output = preview}, fixed_local_time(), nullptr).bundle.video ==
            preview,
        "a run with previews off can use this stem");
    fs::create_directory(directory / "exact" / "graded_exr");
    fs::create_directory(directory / "exact" / "graded_heic");
    expect_refused(
        [&] {
            config::reserve_output(
                {.output = directory / "exact" / "graded.mp4", .exr_frames = true},
                fixed_local_time(), nullptr);
        },
        "an exact output whose EXR directory exists, for an HDR run");
    expect_refused(
        [&] {
            config::reserve_output({.output = directory / "exact" / "graded.mp4",
                                    .exr_frames = true,
                                    .heic_frames = true},
                                   fixed_local_time(), nullptr);
        },
        "an exact output whose HEIC directory exists, for an HDR run that writes it");
    const config::ReservedOutput sdr = config::reserve_output(
        {.output = directory / "exact" / "graded.mp4"}, fixed_local_time(), nullptr);
    KINOMTL_EXPECT(sdr.bundle.video == directory / "exact" / "graded.mp4",
                   "the HDR frame directories do not count for an SDR run");
    touch(directory / "exact" / "framed_frames.safetensors");
    expect_refused(
        [&] {
            config::reserve_output({.output = directory / "exact" / "framed.mp4", .frames = true},
                                   fixed_local_time(), nullptr);
        },
        "an exact output whose frames file exists, for a run that writes it");
    KINOMTL_EXPECT(config::reserve_output({.output = directory / "exact" / "framed.mp4"},
                                          fixed_local_time(), nullptr)
                           .bundle.video == directory / "exact" / "framed.mp4",
                   "the frames file does not count for a run that does not write it");
    expect_refused(
        [&] {
            config::reserve_output({.output = directory / "spelled" / "a.mp4" / "."},
                                   fixed_local_time(), nullptr);
        },
        "an output ending in a directory component names no file");

    // A previous run may have saved only sidecars before it stopped. An exact output must not
    // reuse that stem even when the next run would not select those sidecars.
    const fs::path occupied = directory / "exact" / "occupied.mp4";
    for (const char* suffix :
         {"_stage1.safetensors", ".safetensors", "_text.safetensors",
          "_stage1_conditioning.safetensors", "_stage2_conditioning.safetensors", "_run.json",
          "_console.log", "_config.toml", ".wav", "_orig.mp4"}) {
        const fs::path sidecar = occupied.parent_path() / ("occupied" + std::string(suffix));
        touch(sidecar);
        expect_refused(
            [&] { config::reserve_output({.output = occupied}, fixed_local_time(), nullptr); },
            "an exact output with the existing sidecar " + sidecar.filename().string());
        KINOMTL_EXPECT(
            file_text(sidecar) == "x" && !fs::exists(config::reservation_marker(occupied)),
            "refusing the occupied stem leaves its sidecar intact and no marker");
        fs::remove(sidecar);
    }
    const fs::path held = config::reservation_marker(directory / "exact" / "occupied.wav");
    touch(held);
    expect_refused(
        [&] { config::reserve_output({.output = occupied}, fixed_local_time(), nullptr); },
        "an exact output with a reserved sidecar");
    fs::remove(held);
    fs::create_symlink(directory / "missing", directory / "exact" / "occupied_run.json");
    expect_refused(
        [&] { config::reserve_output({.output = occupied}, fixed_local_time(), nullptr); },
        "an exact output with a dangling sidecar link");
}

void check_generated(const fs::path& directory) {
    const fs::path runs = directory / "runs" / "nested";
    const config::OutputRequest request{.directory = runs,
                                        .default_prefix = "ltx25_768x448x121_s42"};
    const auto stem = [&](const char* suffix) {
        return runs / ("ltx25_768x448x121_s42_20261024_140211" + std::string(suffix));
    };
    const config::ReservedOutput first = reserve_output(request, fixed_local_time(), nullptr);
    KINOMTL_EXPECT(first.bundle.video == stem(".mp4") && fs::is_directory(runs),
                   "the first: the default prefix and the time, its directory made");
    const config::ReservedOutput second = reserve_output(request, fixed_local_time(), nullptr);
    KINOMTL_EXPECT(second.bundle.video == stem("_2.mp4"), "a reserved name moves on to _2");
    touch(stem("_3.wav"));
    touch(stem("_4_run.json"));
    touch(config::reservation_marker(stem("_5_text.safetensors")));
    fs::create_symlink(runs / "missing", stem("_6.mp4"));
    fs::create_directory(stem("_7_vae_frames"));
    const config::ReservedOutput third = reserve_output(request, fixed_local_time(), nullptr);
    KINOMTL_EXPECT(third.bundle.video == stem("_7.mp4"),
                   "past a sidecar, a reservation and a broken link, to _7, whose "
                   "frame directory the run does not write");
    config::OutputRequest frames = request;
    frames.vae_frames = true;
    const config::ReservedOutput fourth = reserve_output(frames, fixed_local_time(), nullptr);
    KINOMTL_EXPECT(fourth.bundle.video == stem("_8.mp4"),
                   "a run that writes frames moves past _7's frame directory");
    config::OutputRequest named = request;
    named.prefix = "my clip";
    KINOMTL_EXPECT(reserve_output(named, fixed_local_time(), nullptr).bundle.video ==
                       runs / "my_clip_20261024_140211.mp4",
                   "a prefix replaces the default");
    config::OutputRequest suffixed = request;
    suffixed.suffix = "take 2";
    KINOMTL_EXPECT(reserve_output(suffixed, fixed_local_time(), nullptr).bundle.video ==
                       runs / "ltx25_768x448x121_s42_take_2_20261024_140211.mp4",
                   "a suffix follows the default prefix, cleaned as a prefix is");
    named.suffix = "b";
    KINOMTL_EXPECT(reserve_output(named, fixed_local_time(), nullptr).bundle.video ==
                       runs / "my_clip_b_20261024_140211.mp4",
                   "a suffix follows a given prefix");
}

}  // namespace

int main() {
    return test::run("output_paths", [] {
        test::TemporaryDirectory directory;
        check_names();
        check_reservation(directory.path);
        check_exact(directory.path);
        check_generated(directory.path);
    });
}
