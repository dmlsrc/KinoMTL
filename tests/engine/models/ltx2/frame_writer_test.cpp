// An HDR run's frame outputs (models/ltx2/frame_writer.hpp). Ten frames of 64 x 64, consumed in two
// parts, give the BT.2100 HLG MP4, the EXR frames and the PQ HEIC frames only once finished, all
// three at once, each directory holding its ten frames and its manifest. When the HEIC directory's
// path is taken after opening, finish() throws naming it, and neither the MP4 nor the EXR frames
// appear. A video-only HDR preview has no frame directory. PNGs for HDR and HEIC without EXR
// are refused. An MP4 with sound whose PNG directory is taken when it opens, after the movie's
// audio track has started, is refused naming that directory, leaves only it, and lets go of the
// samples.
#include "engine/models/ltx2/frame_writer.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "engine/kernels/hdr.hpp"
#include "engine/media/audio_samples.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;

constexpr int kSide = 64;
constexpr int kFrames = 10;

runtime::TensorView frames_view(const runtime::Buffer& buffer, int first, int count) {
    const std::size_t frame_bytes = static_cast<std::size_t>(kSide) * kSide * 3 * 2;
    return runtime::view(buffer, runtime::DType::f16, {count, kSide, kSide, 3},
                         static_cast<std::size_t>(first) * frame_bytes);
}

ltx2::FrameOutputs hdr_outputs(const fs::path& directory, const std::string& stem, int frames) {
    ltx2::FrameOutputs outputs;
    outputs.video = directory / (stem + ".mp4");
    outputs.count = frames;
    outputs.width = kSide;
    outputs.height = kSide;
    outputs.rate = {24, 1};
    outputs.hdr = ltx2::HdrOutputs{kernels::HdrWorking::acescct, kernels::HdrAuthoring::srgb_linear,
                                   directory / (stem + "_exr"), directory / (stem + "_heic")};
    return outputs;
}

std::size_t files_with(const fs::path& directory, const std::string& extension) {
    std::size_t count = 0;
    if (fs::is_directory(directory)) {
        for (const fs::directory_entry& entry : fs::directory_iterator(directory)) {
            count += entry.path().extension() == extension;
        }
    }
    return count;
}

void check_together(runtime::Gpu& gpu, const runtime::Buffer& frames, const fs::path& directory) {
    const ltx2::FrameOutputs outputs = hdr_outputs(directory, "run", kFrames);
    {
        ltx2::FrameWriter writer = ltx2::open_frame_writer(gpu, outputs);
        writer.consume(frames_view(frames, 0, 4), 0);
        writer.consume(frames_view(frames, 4, kFrames - 4), 4);
        KINOMTL_EXPECT(!fs::exists(outputs.video) && !fs::exists(outputs.hdr->exr) &&
                           !fs::exists(outputs.hdr->heic),
                       "no output is at its path before finish()");
        writer.finish();
    }
    KINOMTL_EXPECT(fs::exists(outputs.video), "the MP4 is at its path");
    KINOMTL_EXPECT(files_with(outputs.hdr->exr, ".exr") == kFrames &&
                       fs::exists(outputs.hdr->exr / "manifest.json"),
                   "the EXR directory holds its ten frames and its manifest");
    KINOMTL_EXPECT(files_with(outputs.hdr->heic, ".heic") == kFrames &&
                       fs::exists(outputs.hdr->heic / "manifest.json"),
                   "the HEIC directory holds its ten frames and its manifest");
}

void check_video_only(runtime::Gpu& gpu, const runtime::Buffer& frames, const fs::path& directory) {
    ltx2::FrameOutputs outputs = hdr_outputs(directory, "preview", 2);
    outputs.hdr->exr.clear();
    outputs.hdr->heic.clear();
    ltx2::FrameWriter writer = ltx2::open_frame_writer(gpu, outputs);
    writer.consume(frames_view(frames, 0, 2), 0);
    writer.finish();
    KINOMTL_EXPECT(fs::file_size(outputs.video) > 0 && !fs::exists(directory / "preview_exr") &&
                       !fs::exists(directory / "preview_heic"),
                   "a video-only HDR preview writes its MP4 alone");
}

void check_rollback(runtime::Gpu& gpu, const runtime::Buffer& frames, const fs::path& directory) {
    const ltx2::FrameOutputs outputs = hdr_outputs(directory, "taken", 2);
    {
        ltx2::FrameWriter writer = ltx2::open_frame_writer(gpu, outputs);
        writer.consume(frames_view(frames, 0, 2), 0);
        fs::create_directory(outputs.hdr->heic);
        test::expect_refused([&] { writer.finish(); }, "an HDR run whose HEIC path was taken",
                             "taken_heic: it already exists");
    }
    KINOMTL_EXPECT(!fs::exists(outputs.video) && !fs::exists(outputs.hdr->exr),
                   "neither the MP4 nor the EXR frames appear");
}

void check_refusals(runtime::Gpu& gpu, const fs::path& directory) {
    ltx2::FrameOutputs with_pngs = hdr_outputs(directory, "pngs", 2);
    with_pngs.pngs = directory / "pngs_frames";
    test::expect_refused([&] { ltx2::open_frame_writer(gpu, with_pngs); }, "PNGs for an HDR run",
                         "PNG frames would show an HDR run's codes as SDR");
    ltx2::FrameOutputs without_exr = hdr_outputs(directory, "bare", 2);
    without_exr.hdr->exr.clear();
    test::expect_refused([&] { ltx2::open_frame_writer(gpu, without_exr); },
                         "an HDR run without an EXR directory",
                         "needs a directory for its EXR frames");
    KINOMTL_EXPECT(!fs::exists(directory / "pngs.mp4") && !fs::exists(directory / "bare.mp4"),
                   "a refused HDR run starts no output");
}

std::vector<fs::path> entries(const fs::path& directory) {
    std::vector<fs::path> found;
    for (const fs::directory_entry& entry : fs::directory_iterator(directory)) {
        found.push_back(entry.path().filename());
    }
    std::ranges::sort(found);
    return found;
}

// The MP4 opens first and starts pulling its two seconds of sound; the PNG directory, already
// there, then refuses, and the movie goes unfinished.
void check_companion_failure(runtime::Gpu& gpu, const fs::path& directory) {
    constexpr int kRate = 48000;
    constexpr std::int64_t kSamples = 2 * kRate;
    auto memory =
        std::make_shared<std::vector<float>>(static_cast<std::size_t>(kSamples) * 2, 0.25f);
    const std::weak_ptr<std::vector<float>> watch = memory;
    const fs::path folder = directory / "companion";
    fs::create_directories(folder / "run_frames");
    {
        const media::AudioSamples audio{memory, *memory, kSamples, 2, kRate};
        memory.reset();
        ltx2::FrameOutputs outputs;
        outputs.video = folder / "run.mp4";
        outputs.pngs = folder / "run_frames";
        outputs.count = kFrames;
        outputs.width = kSide;
        outputs.height = kSide;
        outputs.rate = {24, 1};
        outputs.audio = &audio;
        test::expect_refused([&] { ltx2::open_frame_writer(gpu, outputs); },
                             "an MP4 with sound whose PNG directory is taken",
                             "run_frames: it already exists");
    }
    // AVFoundation lets go of its sample buffers soon after the writing is cancelled.
    for (int wait = 0; wait < 100 && !watch.expired(); ++wait) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    KINOMTL_EXPECT(entries(folder) == std::vector<fs::path>{"run_frames"},
                   "the cancelled MP4 leaves no file and no partial");
    KINOMTL_EXPECT(watch.expired(), "the cancelled MP4 still holds the samples");
}

}  // namespace

int main() {
    return kinomtl::test::run("frame_writer", [] {
        const test::TemporaryDirectory directory;
        runtime::Gpu gpu;
        const runtime::Buffer frames =
            test::upload(gpu,
                         test::normal_f16(static_cast<std::size_t>(kFrames * kSide * kSide * 3),
                                          0.0f, 0.4f, 20261108),
                         "decoded frames");
        check_together(gpu, frames, directory.path);
        check_video_only(gpu, frames, directory.path);
        check_rollback(gpu, frames, directory.path);
        check_refusals(gpu, directory.path);
        check_companion_failure(gpu, directory.path);
    });
}
