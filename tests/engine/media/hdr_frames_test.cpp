// The HDR frame sequences (media/hdr_frames.hpp). Ten seeded frames of 32 x 16, more than one group
// of eight, in two appends. Their EXR files, read back through ImageIO, are bit for bit what the
// EXR kernel makes of the same frames, R, G and B in place, for linear Rec.709 from ACEScct and for
// ACEScct from LogC3. Ten frames of gentle gradients, as HEIC files, are 10-bit BT.2100 PQ to
// ImageIO, at the frame's size, and drawn back into a 16-bit PQ bitmap their codes lie within 2% of
// full scale of the PQ kernel's on average, as a lossy encode at 0.95 keeps them. Files are
// frame_000000 onward, and each directory appears only when finished, with the manifest that says
// what it holds. A sequence destroyed unfinished keeps the frames its appends wrote; more frames
// than it holds, frames of another shape and an early finish are refused.
#include "engine/media/hdr_frames.hpp"

#include <CoreGraphics/CGColorSpace.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <print>
#include <string>
#include <vector>

#include "engine/kernels/hdr.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/imageio.hpp"

namespace {

using namespace kinomtl;
using kernels::HdrAuthoring;
using kernels::HdrWorking;
using media::HdrFrames;
namespace fs = std::filesystem;

constexpr int kWidth = 32;
constexpr int kHeight = 16;
constexpr int kFrames = 10;
constexpr FrameRate kRate{24, 1};

std::string contents(const fs::path& path) {
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

runtime::TensorView frames_view(const runtime::Buffer& buffer, int first, int count) {
    const std::size_t frame_bytes = static_cast<std::size_t>(kHeight) * kWidth * 3 * 2;
    return runtime::view(buffer, runtime::DType::f16, {count, kHeight, kWidth, 3},
                         static_cast<std::size_t>(first) * frame_bytes);
}

// What `encode` makes of frame `index`, run alone into a buffer of `values` 16-bit values.
template <class Encode>
std::vector<std::uint16_t> kernel_output(runtime::Gpu& gpu, const runtime::Buffer& frames,
                                         int index, Encode encode) {
    const auto values = static_cast<std::size_t>(kWidth * kHeight * 3);
    const runtime::Buffer output = test::shared(gpu, values * 2, "expected");
    runtime::CommandBuffer commands = gpu.begin("expected frame");
    const runtime::TensorView frame =
        runtime::view(frames, runtime::DType::f16, {kHeight, kWidth, 3},
                      static_cast<std::size_t>(index) * values * 2);
    encode(commands, frame, output);
    gpu.wait(gpu.commit(commands));
    return test::snapshot<std::uint16_t>(output);
}

// The frames in two appends, then finish(): the directory appears only then, with every frame.
void write_sequence(const runtime::Buffer& frames, HdrFrames& sequence, HdrFrames::Format format,
                    const fs::path& directory) {
    sequence.append(frames_view(frames, 0, 3));
    sequence.append(frames_view(frames, 3, kFrames - 3));
    KINOMTL_EXPECT(!fs::exists(directory), "an unfinished sequence is not at its path");
    sequence.finish();
    bool all = true;
    for (int index = 0; index < kFrames; ++index) {
        all = all && fs::exists(directory / HdrFrames::file_name(format, index, kFrames));
    }
    KINOMTL_EXPECT(all && sequence.written() == kFrames,
                   "a finished sequence is at its path with every frame");
}

// Ten frames of gentle gradients in the decoder's range, which a lossy encode keeps closely.
runtime::Buffer smooth_frames(runtime::Gpu& gpu) {
    std::vector<_Float16> values;
    for (int index = 0; index < kFrames; ++index) {
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                for (int c = 0; c < 3; ++c) {
                    values.push_back(
                        static_cast<_Float16>(-0.6 + 0.03 * x + 0.04 * y + 0.2 * c + 0.02 * index));
                }
            }
        }
    }
    return test::upload(gpu, values, "smooth frames");
}

void check_exr(runtime::Gpu& gpu, const runtime::Buffer& frames, const kernels::HdrKernels& kernels,
               const fs::path& root, HdrWorking working, HdrAuthoring authoring,
               const char* label) {
    const fs::path directory = root / (std::string(label) + "_exr");
    {
        HdrFrames sequence(gpu, HdrFrames::Format::exr, directory, nullptr, kWidth, kHeight,
                           kFrames, kRate, working, authoring);
        write_sequence(frames, sequence, HdrFrames::Format::exr, directory);
    }
    std::size_t exact = 0;
    std::size_t count = 0;
    for (int index = 0; index < kFrames; ++index) {
        const std::vector<std::uint16_t> expected =
            kernel_output(gpu, frames, index,
                          [&](runtime::CommandBuffer& commands, const runtime::TensorView& frame,
                              const runtime::Buffer& output) {
                              kernels::encode_hdr_exr(
                                  kernels, commands, frame, working, authoring,
                                  runtime::view(output, runtime::DType::f16, {kHeight, 3, kWidth}));
                          });
        const test::DecodedImage decoded = test::decode_image(
            directory / HdrFrames::file_name(HdrFrames::Format::exr, index, kFrames));
        if (!decoded.ok || decoded.rgb.size() != expected.size()) {
            continue;
        }
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const std::uint16_t bits =
                        expected[static_cast<std::size_t>((y * 3 + 2 - c) * kWidth + x)];
                    const auto value = static_cast<double>(std::bit_cast<_Float16>(bits));
                    exact +=
                        decoded.rgb[static_cast<std::size_t>((y * kWidth + x) * 3 + c)] == value;
                    ++count;
                }
            }
        }
    }
    std::print("EXR {}: {:d} of {:d} values are the kernel's\n", label, exact, count);
    KINOMTL_EXPECT(
        count == static_cast<std::size_t>(kFrames * kWidth * kHeight * 3) && exact == count,
        std::string(label) + ": every EXR value is the kernel's, in its place");
    KINOMTL_EXPECT(contents(directory / "manifest.json") ==
                       HdrFrames::manifest(HdrFrames::Format::exr, kWidth, kHeight, kFrames, kRate,
                                           working, authoring),
                   std::string(label) + ": the manifest is the sequence's");
}

void check_heic(runtime::Gpu& gpu, const runtime::Buffer& frames,
                const kernels::HdrKernels& kernels, const fs::path& root) {
    const fs::path directory = root / "acescct_heic";
    {
        HdrFrames sequence(gpu, HdrFrames::Format::heic, directory, nullptr, kWidth, kHeight,
                           kFrames, kRate, HdrWorking::acescct, HdrAuthoring::srgb_linear);
        write_sequence(frames, sequence, HdrFrames::Format::heic, directory);
    }
    const runtime::Released<CGColorSpaceRef> pq{
        CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ)};
    double worst_mean = 0.0;
    bool tagged = true;
    for (int index = 0; index < kFrames; ++index) {
        const std::vector<std::uint16_t> expected =
            kernel_output(gpu, frames, index,
                          [&](runtime::CommandBuffer& commands, const runtime::TensorView& frame,
                              const runtime::Buffer& output) {
                              kernels::encode_hdr_pq(
                                  kernels, commands, frame, HdrWorking::acescct,
                                  runtime::view(output, runtime::DType::u16, {kHeight, kWidth, 3}));
                          });
        const test::DecodedImage decoded = test::decode_image(
            directory / HdrFrames::file_name(HdrFrames::Format::heic, index, kFrames), pq.get());
        tagged = tagged && decoded.ok && decoded.depth == 10 && decoded.width == kWidth &&
                 decoded.height == kHeight && decoded.profile.find("PQ") != std::string::npos &&
                 decoded.profile.find("2020") != std::string::npos;
        if (!decoded.ok || decoded.rgba16.empty()) {
            continue;
        }
        double difference = 0.0;
        for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(kWidth * kHeight); ++pixel) {
            for (std::size_t c = 0; c < 3; ++c) {
                difference += std::fabs(static_cast<double>(decoded.rgba16[pixel * 4 + c]) -
                                        static_cast<double>(expected[pixel * 3 + c]));
            }
        }
        worst_mean = std::max(worst_mean, difference / (kWidth * kHeight * 3) / 65535.0);
    }
    std::print("HEIC: worst frame's mean difference from the PQ kernel {:.4f} of full scale\n",
               worst_mean);
    KINOMTL_EXPECT(tagged, "every HEIC frame is 10-bit BT.2100 PQ at the frame's size");
    KINOMTL_EXPECT(worst_mean <= 0.02,
                   "every HEIC frame's codes lie within 2% of the PQ kernel's on average");
    KINOMTL_EXPECT(contents(directory / "manifest.json") ==
                       HdrFrames::manifest(HdrFrames::Format::heic, kWidth, kHeight, kFrames, kRate,
                                           HdrWorking::acescct, HdrAuthoring::srgb_linear),
                   "the HEIC manifest is the sequence's");
}

void check_unfinished_and_refusals(runtime::Gpu& gpu, const runtime::Buffer& frames,
                                   const fs::path& root) {
    fs::path partial;
    {
        HdrFrames sequence(gpu, HdrFrames::Format::exr, root / "unfinished_exr", nullptr, kWidth,
                           kHeight, kFrames, kRate, HdrWorking::acescct, HdrAuthoring::acescg);
        partial = sequence.staged().temporary();
        sequence.append(frames_view(frames, 0, 2));
        test::expect_refused([&] { sequence.complete(); }, "an early finish",
                             "2 of its 10 frames were written");
        test::expect_refused([&] { sequence.append(frames_view(frames, 0, kFrames)); },
                             "more frames than the sequence holds", "more than its 10");
        test::expect_refused(
            [&] {
                sequence.append(
                    runtime::view(frames, runtime::DType::f16, {1, kWidth, kHeight, 3}));
            },
            "frames of another shape", "frames must be dense F16");
    }
    KINOMTL_EXPECT(
        !fs::exists(root / "unfinished_exr") && fs::exists(partial) &&
            fs::exists(partial / HdrFrames::file_name(HdrFrames::Format::exr, 1, kFrames)) &&
            !fs::exists(partial / HdrFrames::file_name(HdrFrames::Format::exr, 2, kFrames)),
        "a sequence destroyed unfinished keeps the frames its appends wrote, unpublished");
}

}  // namespace

int main() {
    return kinomtl::test::run("hdr_frames", [] {
        const test::TemporaryDirectory directory;
        runtime::Gpu gpu;
        const kernels::HdrKernels kernels(gpu);
        const runtime::Buffer frames =
            test::upload(gpu,
                         test::normal_f16(static_cast<std::size_t>(kFrames * kWidth * kHeight * 3),
                                          0.1f, 0.5f, 20261108),
                         "decoded frames");
        check_exr(gpu, frames, kernels, directory.path, HdrWorking::acescct,
                  HdrAuthoring::srgb_linear, "srgb_linear");
        check_exr(gpu, frames, kernels, directory.path, HdrWorking::logc3, HdrAuthoring::acescct,
                  "acescct");
        check_heic(gpu, smooth_frames(gpu), kernels, directory.path);
        check_unfinished_and_refusals(gpu, frames, directory.path);
    });
}
