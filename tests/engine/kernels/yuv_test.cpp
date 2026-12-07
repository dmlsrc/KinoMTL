// The YUV kernel against the exact conversion in double. Frames are converted on the GPU into the
// planes of an x420 pixel buffer through CVMetalTextureCache textures and read back on the CPU.
// On random frames that go past [-1, 1], every luma and chroma code is within one code of the
// exact value and nearly all equal it, and the low 6 bits of every sample are zero; a wrong
// matrix, range, siting or plane layout is off by many codes. Four flat patches, red, green,
// blue and 50% gray, give their BT.709 video-range codes exactly.
#include "engine/kernels/yuv.hpp"

#include <CoreVideo/CVPixelBuffer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/pixel_buffer.hpp"

namespace {

using namespace kinomtl;
using runtime::Released;

// 10-bit codes: luma W x H, chroma W / 2 x H / 2.
using Codes = test::X420Codes;

// Converts `rgb`, [H, W, 3] in the decoder's range, on the GPU, and reads the pixel buffer back.
Codes convert(runtime::Gpu& gpu, const kernels::YuvKernels& kernels,
              const std::vector<_Float16>& rgb, int width, int height) {
    runtime::Buffer frame = gpu.new_buffer(rgb.size() * sizeof(_Float16), runtime::Storage::shared,
                                           runtime::Residency::activations, "rgb");
    frame.bytes().copy_from(std::as_bytes(std::span(rgb)).first(rgb.size() * sizeof(_Float16)));
    const Released<CVPixelBufferRef> pixels = test::x420_pixel_buffer(width, height);
    {
        const runtime::Texture luma =
            gpu.plane_texture(pixels.get(), 0, runtime::PlaneFormat::r16_uint, "luma plane");
        const runtime::Texture chroma =
            gpu.plane_texture(pixels.get(), 1, runtime::PlaneFormat::rg16_uint, "chroma plane");
        runtime::CommandBuffer commands = gpu.begin("rgb to x420");
        kernels::encode_rgb_to_x420(kernels, commands,
                                    runtime::view(frame, runtime::DType::f16, {height, width, 3}),
                                    luma, chroma);
        gpu.wait(gpu.commit(commands));
    }
    Codes codes = test::read_x420(pixels.get(), width, height);
    KINOMTL_EXPECT(codes.low_bits_clear,
                   "every sample's low 6 bits are zero, as x420 stores 10 bits");
    return codes;
}

double shown(_Float16 value) {
    return std::clamp((static_cast<double>(value) + 1.0) / 2.0, 0.0, 1.0);
}

int rounded(double value) {
    return static_cast<int>(std::clamp(std::nearbyint(value), 0.0, 1023.0));
}

// BT.709 in 10-bit video range with left-sited chroma, in double.
Codes exact(const std::vector<_Float16>& rgb, int width, int height) {
    const auto pixel = [&](int x, int y, int channel) {
        return shown(rgb[static_cast<std::size_t>((y * width + x) * 3 + channel)]);
    };
    const auto luma_of = [](double r, double g, double b) {
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    Codes codes;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            codes.luma.push_back(
                rounded(64.0 + 876.0 * luma_of(pixel(x, y, 0), pixel(x, y, 1), pixel(x, y, 2))));
        }
    }
    for (int j = 0; j < height / 2; ++j) {
        for (int i = 0; i < width / 2; ++i) {
            std::array<double, 3> m = {0.0, 0.0, 0.0};
            const std::array<int, 3> columns = {std::max(2 * i - 1, 0), 2 * i, 2 * i + 1};
            const std::array<double, 3> weights = {0.125, 0.25,
                                                   0.125};  // [1, 2, 1] / 4, then the rows' mean
            for (int row = 2 * j; row < 2 * j + 2; ++row) {
                for (int k = 0; k < 3; ++k) {
                    for (int channel = 0; channel < 3; ++channel) {
                        m[channel] += weights[k] * pixel(columns[k], row, channel);
                    }
                }
            }
            const double y = luma_of(m[0], m[1], m[2]);
            codes.cb.push_back(rounded(512.0 + 896.0 * (m[2] - y) / 1.8556));
            codes.cr.push_back(rounded(512.0 + 896.0 * (m[0] - y) / 1.5748));
        }
    }
    return codes;
}

struct Agreement {
    int worst = 0;
    std::size_t exact = 0;
    std::size_t count = 0;
};

void tally(Agreement& agreement, const std::vector<int>& gpu, const std::vector<int>& reference) {
    for (std::size_t index = 0; index < gpu.size(); ++index) {
        const int difference = std::abs(gpu[index] - reference[index]);
        agreement.worst = std::max(agreement.worst, difference);
        agreement.exact += difference == 0;
        ++agreement.count;
    }
}

void check_random(runtime::Gpu& gpu, const kernels::YuvKernels& kernels) {
    // 34 x 20: an odd number of chroma columns, so the grid's edge threads are tested.
    constexpr int kWidth = 34;
    constexpr int kHeight = 20;
    const std::vector<_Float16> rgb =
        test::normal_f16(static_cast<std::size_t>(kWidth * kHeight * 3), 0.0f, 0.7f, 20261026);
    const Codes gpu_codes = convert(gpu, kernels, rgb, kWidth, kHeight);
    const Codes reference = exact(rgb, kWidth, kHeight);
    Agreement agreement;
    tally(agreement, gpu_codes.luma, reference.luma);
    tally(agreement, gpu_codes.cb, reference.cb);
    tally(agreement, gpu_codes.cr, reference.cr);
    std::print("random {:d}x{:d}: {:d} of {:d} codes exact, worst {:d}\n", kWidth, kHeight,
               agreement.exact, agreement.count, agreement.worst);
    KINOMTL_EXPECT(agreement.worst <= 1, "a code is more than one code from the exact value");
    KINOMTL_EXPECT(agreement.exact * 100 >= agreement.count * 99,
                   "fewer than 99% of the codes are exact");
}

void check_patches(runtime::Gpu& gpu, const kernels::YuvKernels& kernels) {
    // Four vertical bands of 8 columns: red, green, blue, gray at half, in the decoder's [-1, 1].
    constexpr int kWidth = 32;
    constexpr int kHeight = 8;
    const std::array<std::array<float, 3>, 4> bands = {
        {{1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}, {0, 0, 0}}};
    const std::array<std::array<int, 3>, 4> expected = {
        {{250, 409, 960}, {691, 167, 105}, {127, 960, 471}, {502, 512, 512}}};
    const std::array<const char*, 4> names = {"red", "green", "blue", "gray"};
    std::vector<_Float16> rgb;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            for (int channel = 0; channel < 3; ++channel) {
                rgb.push_back(static_cast<_Float16>(bands[x / 8][channel]));
            }
        }
    }
    const Codes codes = convert(gpu, kernels, rgb, kWidth, kHeight);
    for (int band = 0; band < 4; ++band) {
        bool luma_ok = true;
        for (int y = 0; y < kHeight; ++y) {
            for (int x = band * 8; x < band * 8 + 8; ++x) {
                luma_ok = luma_ok &&
                          codes.luma[static_cast<std::size_t>(y * kWidth + x)] == expected[band][0];
            }
        }
        // Chroma samples whose three columns all lie inside the band.
        bool chroma_ok = true;
        for (int j = 0; j < kHeight / 2; ++j) {
            for (int i = band * 4 + 1; i < band * 4 + 4; ++i) {
                const auto index = static_cast<std::size_t>(j * (kWidth / 2) + i);
                chroma_ok = chroma_ok && codes.cb[index] == expected[band][1] &&
                            codes.cr[index] == expected[band][2];
            }
        }
        std::print("{}: Y {:d}, Cb {:d}, Cr {:d}\n", names[band],
                   codes.luma[static_cast<std::size_t>(band * 8 + 4)],
                   codes.cb[static_cast<std::size_t>(band * 4 + 2)],
                   codes.cr[static_cast<std::size_t>(band * 4 + 2)]);
        KINOMTL_EXPECT(luma_ok && chroma_ok,
                       std::string(names[band]) + ": the codes are not BT.709's video-range codes");
    }
}

void check_contract_refusals(runtime::Gpu& gpu, const kernels::YuvKernels& kernels) {
    const auto plane = [&](int side, std::size_t index, runtime::PlaneFormat format) {
        // The texture retains its pixel buffer.
        const Released<CVPixelBufferRef> pixels = test::x420_pixel_buffer(side, side);
        return gpu.plane_texture(pixels.get(), index, format, "yuv contract plane");
    };
    const auto luma = plane(4, 0, runtime::PlaneFormat::r16_uint);
    auto chroma_source = plane(4, 1, runtime::PlaneFormat::rg16_uint);
    runtime::Texture chroma;
    chroma = std::move(chroma_source);
    auto larger_chroma = plane(8, 1, runtime::PlaneFormat::rg16_uint);
    const runtime::Texture wrong_luma(std::move(larger_chroma));
    const auto wrong_chroma = plane(2, 0, runtime::PlaneFormat::r16_uint);
    KINOMTL_EXPECT(chroma.valid() && chroma.width() == 2 && chroma.height() == 2 &&
                       chroma.format() == runtime::PlaneFormat::rg16_uint,
                   "texture move assignment carries dimensions and the two-channel format");
    KINOMTL_EXPECT(wrong_luma.valid() && wrong_luma.width() == 4 && wrong_luma.height() == 4 &&
                       wrong_luma.format() == runtime::PlaneFormat::rg16_uint,
                   "texture move construction carries dimensions and the two-channel format");
    KINOMTL_EXPECT(luma.width() == 4 && luma.height() == 4 && wrong_chroma.width() == 2 &&
                       wrong_chroma.height() == 2 &&
                       wrong_chroma.format() == runtime::PlaneFormat::r16_uint,
                   "the wrong-format controls have exactly the required plane dimensions");

    // None of these commands is submitted, including an unexpectedly accepted malformed encode.
    const auto storage = gpu.new_buffer(512, runtime::Storage::gpu_only,
                                        runtime::Residency::activations, "yuv contracts");
    const auto frame = runtime::view(storage, runtime::DType::f16, {4, 4, 3}, 2);
    const auto refused = [&](auto&& encode, std::string_view reason = {}) {
        auto commands = gpu.begin("yuv contract refusal");
        try {
            encode(commands);
        } catch (const Error& error) {
            return std::string_view(error.what()).find(reason) != std::string_view::npos;
        }
        return false;
    };
    KINOMTL_EXPECT(!refused([&](auto& commands) {
        kernels::encode_rgb_to_x420(kernels, commands, frame, luma, chroma);
    }),
                   "an RGB frame needs only half alignment with correctly typed planes");
    const auto unaligned = runtime::view(storage, runtime::DType::f16, {4, 4, 3}, 3);
    KINOMTL_EXPECT(refused([&](auto& commands) {
                       kernels::encode_rgb_to_x420(kernels, commands, unaligned, luma, chroma);
                   }),
                   "an RGB address between half boundaries is refused");
    KINOMTL_EXPECT(refused(
                       [&](auto& commands) {
                           kernels::encode_rgb_to_x420(kernels, commands, frame, wrong_luma,
                                                       chroma);
                       },
                       "x420 requires"),
                   "a correctly sized RG16Uint luma plane is refused for its format");
    KINOMTL_EXPECT(refused(
                       [&](auto& commands) {
                           kernels::encode_rgb_to_x420(kernels, commands, frame, luma,
                                                       wrong_chroma);
                       },
                       "x420 requires"),
                   "a correctly sized R16Uint chroma plane is refused for its format");

    auto oversized = frame;
    constexpr std::int64_t kWide = std::int64_t{1} << 31;
    oversized.shape = {2, kWide, 3};
    oversized.strides = {3 * kWide, 3, 1};
    KINOMTL_EXPECT(refused(
                       [&](auto& commands) {
                           kernels::encode_rgb_to_x420(kernels, commands, oversized, luma, chroma);
                       },
                       "the RGB elements"),
                   "RGB elements exceeding uint32 are refused before plane dimension checks");
}

}  // namespace

int main() {
    return kinomtl::test::run("yuv", [] {
        runtime::Gpu gpu;
        const kernels::YuvKernels kernels(gpu);
        check_random(gpu, kernels);
        check_patches(gpu, kernels);
        check_contract_refusals(gpu, kernels);
    });
}
