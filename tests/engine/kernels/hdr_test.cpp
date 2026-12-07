// The HDR kernels (kernels/hdr.hpp) against FP64 references written here from the documents:
// AMPAS S-2016-001 (ACEScct), ARRI's LogC3 at EI 800, SMPTE ST 2084 (PQ) and ITU-R BT.2100 (HLG).
//
// The references meet published values first: ACEScct's and LogC3's codes for 0, 18% grey and 1.0;
// PQ at 100 cd/m2 as colour-science documents it, 0.508078421517399, and BT.2408's 58% at 203; the
// HLG OETF at 1 / 12 and at 1; HLG for BT.2408's reference white at 75%, for the reference
// display's peak at 1.0, and for Rec.709 blue at 0.18 at 0.5136, where CoreImage's scale, from the
// mean of luminance and the largest component, gives 0.4386.
//
// Then each kernel converts, for both working signals, frames of every FP16 value from -1.25 to
// 1.25 as gray pixels, of seeded random colors, and of edge values: -1 and 1, values beyond them,
// NaN and -inf, which read as working code 0, and +inf, which reads as 1. Each output meets the
// exact value within a bound of its own: the output's rounding, plus FP32's error where light
// meets the primaries matrix, 2^-19 of the magnitudes that meet there, so that a component that
// cancels to near zero is held to what FP32 can do. EXR values, each row's B, G and R in turn,
// lie within 1.125 FP16 half-spacings plus that, and at least 99% are the correctly rounded value,
// all of them where the EXR holds the working codes. PQ codes lie within 3 of the exact codes over
// that interval: the rounding, and FP32's PQ, whose exponent m2 of 78.8 multiplies the base's
// error. HLG luma and chroma codes lie within half a code of the exact unrounded codes, plus their
// share of the interval, and their low 6 bits are zero. A gray at the decoder value nearest working
// light 1.0 lands on HLG luma 721 (75%) with neutral chroma, and within 3 of PQ code 38055 (58%).
// The kernels' refusals of views and planes of another type or shape close the test.
#include "engine/kernels/hdr.hpp"

#include <CoreVideo/CVPixelBuffer.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <print>
#include <string>
#include <vector>

#include "engine/kernels/primaries.hpp"
#include "engine/runtime/core_foundation.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/pixel_buffer.hpp"

namespace {

using namespace kinomtl;
using kernels::HdrAuthoring;
using kernels::HdrWorking;
using kernels::Matrix3;
using kernels::Primaries;
using runtime::Released;
using Rgb = std::array<double, 3>;

// ---- The references, from the documents ----

// The working code of decoder value x: clip((x + 1) / 2, 0, 1), NaN as 0, as the kernels' clamp
// reads it.
double working_code(double x) {
    return std::isnan(x) ? 0.0 : std::clamp((x + 1.0) / 2.0, 0.0, 1.0);
}

// S-2016-001.
double acescct_to_linear(double code) {
    return code > 0.155251141552511 ? std::exp2(code * 17.52 - 9.72)
                                    : (code - 0.0729055341958355) / 10.5402377416545;
}

double linear_to_acescct(double light) {
    const double x = std::max(light, 0.0);
    return std::clamp(
        x > 0.0078125 ? (std::log2(x) + 9.72) / 17.52 : 10.5402377416545 * x + 0.0729055341958355,
        0.0, 1.0);
}

// ARRI LogC3 at EI 800.
double logc3_to_linear(double code) {
    constexpr double kCut = 0.010591;
    constexpr double kA = 5.555556;
    constexpr double kB = 0.052272;
    constexpr double kC = 0.247190;
    constexpr double kD = 0.385537;
    constexpr double kE = 5.367655;
    constexpr double kF = 0.092809;
    return code >= kE * kCut + kF ? (std::pow(10.0, (code - kD) / kC) - kB) / kA : (code - kF) / kE;
}

// ST 2084's inverse EOTF of y = F_D / 10000, clipped to [0, 1], with its constants as the
// standard writes them.
double pq(double y) {
    constexpr double kM1 = 2610.0 / 4096.0 / 4.0;
    constexpr double kM2 = 2523.0 / 4096.0 * 128.0;
    constexpr double kC1 = 3424.0 / 4096.0;
    constexpr double kC2 = 2413.0 / 4096.0 * 32.0;
    constexpr double kC3 = 2392.0 / 4096.0 * 32.0;
    const double p = std::pow(std::clamp(y, 0.0, 1.0), kM1);
    return std::pow((kC1 + kC2 * p) / (1.0 + kC3 * p), kM2);
}

// BT.2100's HLG OETF, E clipped to [0, 1].
double hlg_oetf(double e) {
    constexpr double kA = 0.17883277;
    const double b = 1.0 - 4.0 * kA;
    const double c = 0.5 - kA * std::log(4.0 * kA);
    const double clipped = std::clamp(e, 0.0, 1.0);
    return clipped <= 1.0 / 12.0 ? std::sqrt(3.0 * clipped) : kA * std::log(12.0 * clipped - b) + c;
}

constexpr Rgb kBt2020Luma = {0.2627, 0.6780, 0.0593};

double dot(const Rgb& a, const Rgb& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// BT.2100's HLG of nonnegative BT.2020 display light over L_W: the reference display's inverse
// OOTF (L_W 1000, L_B 0, gamma 1.2), then the OETF.
Rgb hlg(const Rgb& light) {
    const double y = dot(kBt2020Luma, light);
    const double scale = y > 0.0 ? std::pow(y, (1.0 - 1.2) / 1.2) : 0.0;
    return {hlg_oetf(light[0] * scale), hlg_oetf(light[1] * scale), hlg_oetf(light[2] * scale)};
}

Rgb working_light(const Rgb& codes, HdrWorking working) {
    Rgb light{};
    for (std::size_t c = 0; c < 3; ++c) {
        light[c] = working == HdrWorking::acescct ? acescct_to_linear(codes[c])
                                                  : logc3_to_linear(codes[c]);
    }
    return light;
}

Rgb clipped(const Rgb& light) {
    return {std::max(light[0], 0.0), std::max(light[1], 0.0), std::max(light[2], 0.0)};
}

Primaries working_primaries(HdrWorking working) {
    return working == HdrWorking::acescct ? Primaries::acescg : Primaries::rec709;
}

// M v, and per row the magnitudes that meet there, sum |M_ij| |v_j|: FP32's error in a row is a
// small multiple of its magnitude, however near zero the row's value cancels.
struct Applied {
    Rgb value{};
    Rgb magnitude{};
};

Applied multiplied(const Matrix3& m, const Rgb& v) {
    Applied result;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result.value[row] += m[row * 3 + column] * v[column];
            result.magnitude[row] += std::fabs(m[row * 3 + column] * v[column]);
        }
    }
    return result;
}

// FP32's relative error where light meets a matrix, with the decode's before it.
constexpr double kFp32Slack = 0x1p-19;

// ---- Frames ----

// Decoder values, F16 [H, W, 3].
struct Frame {
    int width = 0;
    int height = 0;
    std::vector<_Float16> values;

    std::size_t pixels() const { return values.size() / 3; }
    Rgb codes(std::size_t pixel) const {
        return {working_code(static_cast<double>(values[pixel * 3])),
                working_code(static_cast<double>(values[pixel * 3 + 1])),
                working_code(static_cast<double>(values[pixel * 3 + 2]))};
    }
};

// Every finite FP16 value from -1.25 to 1.25, both zeros among them, as a gray pixel, 256 to a
// row; zeros fill the last rows out to an even count.
Frame gray_frame() {
    Frame frame{256, 0, {}};
    for (std::uint32_t bits = 0; bits < 0x10000; ++bits) {
        const auto value = std::bit_cast<_Float16>(static_cast<std::uint16_t>(bits));
        const auto wide = static_cast<double>(value);
        if (std::isfinite(wide) && std::fabs(wide) <= 1.25) {
            frame.values.insert(frame.values.end(), {value, value, value});
        }
    }
    const std::size_t rows = (frame.pixels() + 255) / 256;
    frame.height = static_cast<int>(rows + rows % 2);
    frame.values.resize(static_cast<std::size_t>(frame.width * frame.height) * 3,
                        static_cast<_Float16>(0.0f));
    return frame;
}

Frame color_frame() { return {64, 64, test::normal_f16(64 * 64 * 3, 0.0f, 0.6f, 20261108)}; }

Frame edge_frame() {
    const _Float16 nan = test::fp16_nan();
    const auto infinity = static_cast<_Float16>(std::numeric_limits<float>::infinity());
    const auto v = [](float value) { return static_cast<_Float16>(value); };
    return {
        4, 2, {nan,      -infinity, infinity, v(-1.0f),  v(1.0f),  v(0.0f),  v(-1.25f), v(1.25f),
               v(0.5f),  v(1.0f),   v(1.0f),  v(1.0f),   v(-1.0f), v(-1.0f), v(-1.0f),  infinity,
               infinity, infinity,  v(0.25f), v(-0.75f), v(0.9f),  nan,      nan,       nan}};
}

// ---- The kernels ----

runtime::TensorView frame_view(const runtime::Buffer& buffer, const Frame& frame) {
    return runtime::view(buffer, runtime::DType::f16, {frame.height, frame.width, 3});
}

std::vector<_Float16> run_exr(runtime::Gpu& gpu, const kernels::HdrKernels& kernels,
                              const Frame& frame, HdrWorking working, HdrAuthoring authoring) {
    const runtime::Buffer input = test::upload(gpu, frame.values, "hdr frame");
    const runtime::Buffer output = test::nan_buffer(gpu, frame.pixels() * 3, "exr pixels");
    runtime::CommandBuffer commands = gpu.begin("hdr exr");
    kernels::encode_hdr_exr(
        kernels, commands, frame_view(input, frame), working, authoring,
        runtime::view(output, runtime::DType::f16, {frame.height, 3, frame.width}));
    gpu.wait(gpu.commit(commands));
    return test::snapshot<_Float16>(output);
}

std::vector<std::uint16_t> run_pq(runtime::Gpu& gpu, const kernels::HdrKernels& kernels,
                                  const Frame& frame, HdrWorking working) {
    const runtime::Buffer input = test::upload(gpu, frame.values, "hdr frame");
    const runtime::Buffer output =
        test::upload(gpu, std::vector<std::uint16_t>(frame.pixels() * 3, 0x1357), "pq codes");
    runtime::CommandBuffer commands = gpu.begin("hdr pq");
    kernels::encode_hdr_pq(
        kernels, commands, frame_view(input, frame), working,
        runtime::view(output, runtime::DType::u16, {frame.height, frame.width, 3}));
    gpu.wait(gpu.commit(commands));
    return test::snapshot<std::uint16_t>(output);
}

test::X420Codes run_hlg(runtime::Gpu& gpu, const kernels::HdrKernels& kernels, const Frame& frame,
                        HdrWorking working) {
    const runtime::Buffer input = test::upload(gpu, frame.values, "hdr frame");
    const Released<CVPixelBufferRef> pixels = test::x420_pixel_buffer(frame.width, frame.height);
    {
        const runtime::Texture luma =
            gpu.plane_texture(pixels.get(), 0, runtime::PlaneFormat::r16_uint, "luma plane");
        const runtime::Texture chroma =
            gpu.plane_texture(pixels.get(), 1, runtime::PlaneFormat::rg16_uint, "chroma plane");
        runtime::CommandBuffer commands = gpu.begin("hdr hlg");
        kernels::encode_hdr_hlg(kernels, commands, frame_view(input, frame), working, luma, chroma);
        gpu.wait(gpu.commit(commands));
    }
    return test::read_x420(pixels.get(), frame.width, frame.height);
}

const char* name(HdrWorking working) {
    return working == HdrWorking::acescct ? "ACEScct" : "LogC3";
}

const char* name(HdrAuthoring authoring) {
    switch (authoring) {
        case HdrAuthoring::srgb_linear:
            return "SRGB_LINEAR";
        case HdrAuthoring::acescg:
            return "ACESCG";
        case HdrAuthoring::acescct:
            return "ACESCCT";
    }
    return "";
}

// ---- The checks ----

void check_references() {
    struct Pair {
        double code;
        double light;
    };
    // S-2016-001's ACEScct of 0, 18% grey and 1.0, to the 7 digits it is quoted to; decoded, half
    // a unit in the last of them times the curve's slope there, at most 12.2.
    for (const Pair pair :
         std::array<Pair, 3>{{{0.0729055, 0.0}, {0.4135884, 0.18}, {0.5547945, 1.0}}}) {
        KINOMTL_EXPECT(std::fabs(linear_to_acescct(pair.light) - pair.code) <= 5e-8,
                       "ACEScct of " + std::to_string(pair.light) + " is S-2016-001's");
        KINOMTL_EXPECT(std::fabs(acescct_to_linear(pair.code) - pair.light) <= 5e-8 * 12.2,
                       "ACEScct code " + std::to_string(pair.code) + " decodes to its light");
    }
    // ARRI's LogC3 (EI 800) codes for 0, 18% grey and 1.0, to the 6 digits ARRI quotes; decoded,
    // half a unit in the last of them times the curve's slope there, at most 9.4.
    for (const Pair pair :
         std::array<Pair, 3>{{{0.092809, 0.0}, {0.391007, 0.18}, {0.570632, 1.0}}}) {
        KINOMTL_EXPECT(std::fabs(logc3_to_linear(pair.code) - pair.light) <= 5e-7 * 9.4,
                       "LogC3 code " + std::to_string(pair.code) + " decodes to its light");
    }
    // colour-science's eotf_ST2084 example; BT.2408's 58% for 203 cd/m2; the peak.
    KINOMTL_EXPECT(std::fabs(pq(0.01) - 0.508078421517399) <= 1e-12, "PQ of 100 cd/m2");
    KINOMTL_EXPECT(std::fabs(pq(0.0203) - 0.58) <= 1e-3, "PQ of 203 cd/m2 is 58%");
    KINOMTL_EXPECT(pq(1.0) == 1.0, "PQ of 10000 cd/m2 is 1");
    KINOMTL_EXPECT(
        std::fabs(hlg_oetf(1.0 / 12.0) - 0.5) <= 1e-15 && std::fabs(hlg_oetf(1.0) - 1.0) <= 1e-6,
        "the HLG OETF takes 1 / 12 to 0.5 and 1 to 1");
    const double white = kernels::kHdrReferenceWhite / 1000.0;
    const Rgb reference_white = hlg({white, white, white});
    const Rgb peak = hlg({1.0, 1.0, 1.0});
    const Applied blue = multiplied(primaries_matrix(Primaries::rec709, Primaries::bt2020),
                                    {0.0, 0.0, 0.18 * white});
    const double blue_signal = hlg(blue.value)[2];
    std::print("HLG: reference white {:.5f}, peak {:.6f}, Rec.709 blue at 0.18 {:.5f}\n",
               reference_white[0], peak[0], blue_signal);
    KINOMTL_EXPECT(std::fabs(reference_white[0] - 0.75) <= 2e-4,
                   "HLG puts reference white at BT.2408's 75%");
    KINOMTL_EXPECT(std::fabs(peak[0] - 1.0) <= 1e-6, "HLG puts the display's peak at 1");
    KINOMTL_EXPECT(std::fabs(blue_signal - 0.5136) <= 1e-4,
                   "HLG scales Rec.709 blue at 0.18 by BT.2020 luminance, to 0.5136");
}

void check_exr(runtime::Gpu& gpu, const kernels::HdrKernels& kernels, const Frame& frame,
               const char* label, HdrWorking working, HdrAuthoring authoring) {
    const std::vector<_Float16> output = run_exr(gpu, kernels, frame, working, authoring);
    const bool codes_only = authoring == HdrAuthoring::acescct && working == HdrWorking::acescct;
    const bool to_acescct = authoring == HdrAuthoring::acescct && !codes_only;
    const Matrix3 m = primaries_matrix(
        working_primaries(working),
        authoring == HdrAuthoring::srgb_linear ? Primaries::rec709 : Primaries::acescg);
    double worst = 0.0;
    std::size_t exact = 0;
    std::size_t count = 0;
    bool finite = true;
    const auto width = static_cast<std::size_t>(frame.width);
    for (std::size_t pixel = 0; pixel < frame.pixels(); ++pixel) {
        const Rgb codes = frame.codes(pixel);
        Rgb expected = codes;
        Rgb slack{};
        if (!codes_only) {
            const Applied applied = multiplied(m, working_light(codes, working));
            for (std::size_t c = 0; c < 3; ++c) {
                // ACEScct's slope is at most 10.54, its toe's.
                expected[c] = to_acescct ? linear_to_acescct(applied.value[c]) : applied.value[c];
                slack[c] = (to_acescct ? 10.6 : 1.0) * kFp32Slack * applied.magnitude[c];
            }
        }
        for (std::size_t c = 0; c < 3; ++c) {
            // Channel c of the pixel, in its row's plane 2 - c: B, G, R.
            const _Float16 value = output[((pixel / width) * 3 + 2 - c) * width + pixel % width];
            if (!std::isfinite(static_cast<double>(value))) {
                finite = false;
                continue;
            }
            const double bound =
                test::kFp16Tolerance * test::fp16_half_spacing(expected[c]) + slack[c];
            worst = std::max(worst, std::fabs(static_cast<double>(value) - expected[c]) / bound);
            exact += value == static_cast<_Float16>(expected[c]);
            ++count;
        }
    }
    std::print("EXR {} {} from {}: {:d} of {:d} values exact, worst {:.3f} of its bound\n", label,
               name(authoring), name(working), exact, count, worst);
    KINOMTL_EXPECT(finite && worst <= 1.0, "every EXR value is the exact one within its bound");
    KINOMTL_EXPECT(codes_only ? exact == count : exact * 100 >= count * 99,
                   codes_only ? "the EXR holds the working codes exactly"
                              : "at least 99% of EXR values are correctly rounded");
}

void check_pq(runtime::Gpu& gpu, const kernels::HdrKernels& kernels, const Frame& frame,
              const char* label, HdrWorking working) {
    const std::vector<std::uint16_t> output = run_pq(gpu, kernels, frame, working);
    const Matrix3 m = primaries_matrix(working_primaries(working), Primaries::bt2020);
    const double scale = kernels::kHdrReferenceWhite / 10000.0;
    double worst = 0.0;   // the largest distance from the exact unrounded code
    double excess = 0.0;  // the largest distance beyond the allowed interval
    for (std::size_t pixel = 0; pixel < frame.pixels(); ++pixel) {
        const Applied applied = multiplied(m, clipped(working_light(frame.codes(pixel), working)));
        for (std::size_t c = 0; c < 3; ++c) {
            const double y = std::max(applied.value[c] * scale, 0.0);
            const double delta = kFp32Slack * (applied.magnitude[c] * scale + y);
            const double low = 65535.0 * pq(std::max(y - delta, 0.0)) - 3.0;
            const double high = 65535.0 * pq(y + delta) + 3.0;
            const double code = output[pixel * 3 + c];
            worst = std::max(worst, std::fabs(code - 65535.0 * pq(y)));
            excess = std::max({excess, low - code, code - high});
        }
    }
    std::print("PQ {} from {}: worst {:.2f} codes from exact\n", label, name(working), worst);
    KINOMTL_EXPECT(excess <= 0.0, "every PQ code is within 3 of the exact codes FP32 can reach");
}

void check_hlg(runtime::Gpu& gpu, const kernels::HdrKernels& kernels, const Frame& frame,
               const char* label, HdrWorking working) {
    const test::X420Codes codes = run_hlg(gpu, kernels, frame, working);
    const Matrix3 m = primaries_matrix(working_primaries(working), Primaries::bt2020);
    const double scale = kernels::kHdrReferenceWhite / 1000.0;
    // Each pixel's exact HLG signal, and how far FP32 may move each component: the most it moves
    // over the corners of the display light's interval, and FP32's own pow, log and sqrt.
    std::vector<Rgb> signal(frame.pixels());
    std::vector<Rgb> slack(frame.pixels());
    for (std::size_t pixel = 0; pixel < frame.pixels(); ++pixel) {
        const Applied applied = multiplied(m, clipped(working_light(frame.codes(pixel), working)));
        Rgb light{};
        Rgb delta{};
        for (std::size_t c = 0; c < 3; ++c) {
            light[c] = std::max(applied.value[c] * scale, 0.0);
            delta[c] = kFp32Slack * (applied.magnitude[c] * scale + light[c]);
        }
        signal[pixel] = hlg(light);
        Rgb moved{};
        for (unsigned corner = 0; corner < 8; ++corner) {
            Rgb shifted{};
            for (std::size_t c = 0; c < 3; ++c) {
                const double sign = ((corner >> c) & 1u) != 0 ? 1.0 : -1.0;
                shifted[c] = std::max(light[c] + sign * delta[c], 0.0);
            }
            const Rgb other = hlg(shifted);
            for (std::size_t c = 0; c < 3; ++c) {
                moved[c] = std::max(moved[c], std::fabs(other[c] - signal[pixel][c]));
            }
        }
        for (std::size_t c = 0; c < 3; ++c) {
            slack[pixel][c] = moved[c] + 2e-6;
        }
    }
    const auto magnitudes = [](const Rgb& v) {
        return Rgb{std::fabs(v[0]), std::fabs(v[1]), std::fabs(v[2])};
    };
    double worst = 0.0;  // in units of each code's bound
    const auto meet = [&](double code, double exact, double share) {
        worst = std::max(worst, std::fabs(code - exact) / (0.5 + share + 1e-3));
    };
    const auto width = static_cast<std::size_t>(frame.width);
    for (std::size_t pixel = 0; pixel < frame.pixels(); ++pixel) {
        meet(codes.luma[pixel], 64.0 + 876.0 * dot(kBt2020Luma, signal[pixel]),
             876.0 * dot(kBt2020Luma, slack[pixel]));
    }
    const Rgb cb = {-0.2627 / 1.8814, -0.6780 / 1.8814, (1.0 - 0.0593) / 1.8814};
    const Rgb cr = {(1.0 - 0.2627) / 1.4746, -0.6780 / 1.4746, -0.0593 / 1.4746};
    for (std::size_t j = 0; j < static_cast<std::size_t>(frame.height) / 2; ++j) {
        for (std::size_t i = 0; i < width / 2; ++i) {
            Rgb mean{};
            double cb_share = 0.0;
            double cr_share = 0.0;
            const std::array<std::size_t, 3> columns = {i == 0 ? 0 : 2 * i - 1, 2 * i, 2 * i + 1};
            const std::array<double, 3> weights = {0.125, 0.25, 0.125};
            for (std::size_t row = 2 * j; row < 2 * j + 2; ++row) {
                for (std::size_t k = 0; k < 3; ++k) {
                    const std::size_t pixel = row * width + columns[k];
                    for (std::size_t c = 0; c < 3; ++c) {
                        mean[c] += weights[k] * signal[pixel][c];
                    }
                    cb_share += weights[k] * 896.0 * dot(magnitudes(cb), slack[pixel]);
                    cr_share += weights[k] * 896.0 * dot(magnitudes(cr), slack[pixel]);
                }
            }
            const std::size_t index = j * (width / 2) + i;
            meet(codes.cb[index], 512.0 + 896.0 * dot(cb, mean), cb_share);
            meet(codes.cr[index], 512.0 + 896.0 * dot(cr, mean), cr_share);
        }
    }
    std::print("HLG {} from {}: worst {:.3f} of its bound\n", label, name(working), worst);
    KINOMTL_EXPECT(codes.low_bits_clear,
                   "every sample's low 6 bits are zero, as x420 stores 10 bits");
    KINOMTL_EXPECT(worst <= 1.0, "every HLG code is the exact one within its bound");
}

// A gray at the decoder value nearest working light 1.0, BT.2408's HDR reference white.
void check_reference_white(runtime::Gpu& gpu, const kernels::HdrKernels& kernels) {
    for (const HdrWorking working : {HdrWorking::acescct, HdrWorking::logc3}) {
        const double code =
            working == HdrWorking::acescct ? 0.5547945205479452 : 0.5706315581204173;
        const Frame frame{2, 2, std::vector<_Float16>(12, static_cast<_Float16>(2.0 * code - 1.0))};
        const test::X420Codes hlg_codes = run_hlg(gpu, kernels, frame, working);
        const std::vector<std::uint16_t> pq_codes = run_pq(gpu, kernels, frame, working);
        std::print("{} reference white: HLG luma {:d}, chroma {:d} {:d}; PQ {:d}\n", name(working),
                   hlg_codes.luma[0], hlg_codes.cb[0], hlg_codes.cr[0], pq_codes[0]);
        KINOMTL_EXPECT(std::ranges::all_of(hlg_codes.luma, [](int y) { return y == 721; }) &&
                           hlg_codes.cb[0] == 512 && hlg_codes.cr[0] == 512,
                       "reference white is HLG luma 721, 75%, with neutral chroma");
        KINOMTL_EXPECT(
            std::ranges::all_of(
                pq_codes,
                [](std::uint16_t value) { return std::abs(static_cast<int>(value) - 38055) <= 3; }),
            "reference white is PQ code 38055, 58%, within 3");
    }
}

void check_refusals(runtime::Gpu& gpu, const kernels::HdrKernels& kernels) {
    const runtime::Buffer storage = test::shared(gpu, 1024, "hdr contracts");
    const auto frame = runtime::view(storage, runtime::DType::f16, {2, 2, 3});
    const auto exr = runtime::view(storage, runtime::DType::f16, {2, 3, 2});
    const auto codes = runtime::view(storage, runtime::DType::u16, {2, 2, 3});
    const Released<CVPixelBufferRef> pixels = test::x420_pixel_buffer(2, 2);
    const runtime::Texture luma =
        gpu.plane_texture(pixels.get(), 0, runtime::PlaneFormat::r16_uint, "luma plane");
    const runtime::Texture chroma =
        gpu.plane_texture(pixels.get(), 1, runtime::PlaneFormat::rg16_uint, "chroma plane");
    // None of these commands is submitted.
    test::expect_refused(
        [&] {
            auto commands = gpu.begin("hdr refusal");
            kernels::encode_hdr_exr(kernels, commands,
                                    runtime::view(storage, runtime::DType::f32, {2, 2, 3}),
                                    HdrWorking::acescct, HdrAuthoring::acescg, exr);
        },
        "an FP32 frame", "the frame must be dense F16 [H, W, 3]");
    test::expect_refused(
        [&] {
            auto commands = gpu.begin("hdr refusal");
            kernels::encode_hdr_exr(kernels, commands, frame, HdrWorking::acescct,
                                    HdrAuthoring::acescg,
                                    runtime::view(storage, runtime::DType::f16, {2, 2, 3}));
        },
        "an EXR output of interleaved pixels", "the output must be dense F16 [H, 3, W]");
    test::expect_refused(
        [&] {
            auto commands = gpu.begin("hdr refusal");
            kernels::encode_hdr_exr(kernels, commands, frame, HdrWorking::logc3,
                                    HdrAuthoring::srgb_linear,
                                    runtime::view(storage, runtime::DType::f16, {2, 3, 1}));
        },
        "an EXR output of another size", "at the frame's size");
    test::expect_refused(
        [&] {
            auto commands = gpu.begin("hdr refusal");
            kernels::encode_hdr_pq(kernels, commands, frame, HdrWorking::acescct, exr);
        },
        "FP16 PQ codes", "the output must be dense U16 [H, W, 3]");
    test::expect_refused(
        [&] {
            auto commands = gpu.begin("hdr refusal");
            kernels::encode_hdr_hlg(kernels, commands,
                                    runtime::view(storage, runtime::DType::f16, {2, 3, 3}),
                                    HdrWorking::acescct, luma, chroma);
        },
        "an HLG frame of odd width", "4:2:0 needs an even width and height");
    test::expect_refused(
        [&] {
            auto commands = gpu.begin("hdr refusal");
            kernels::encode_hdr_hlg(kernels, commands, frame, HdrWorking::acescct, chroma, luma);
        },
        "HLG planes swapped", "x420 requires");
    KINOMTL_EXPECT(!test::refused([&] {
        auto commands = gpu.begin("hdr acceptance");
        kernels::encode_hdr_exr(kernels, commands, frame, HdrWorking::acescct,
                                HdrAuthoring::acescct, exr);
        kernels::encode_hdr_pq(kernels, commands, frame, HdrWorking::logc3, codes);
        kernels::encode_hdr_hlg(kernels, commands, frame, HdrWorking::logc3, luma, chroma);
    }),
                   "well-formed views and planes are accepted");
}

}  // namespace

int main() {
    return kinomtl::test::run("hdr", [] {
        check_references();
        runtime::Gpu gpu;
        const kernels::HdrKernels kernels(gpu);
        const Frame grays = gray_frame();
        const Frame colors = color_frame();
        const Frame edges = edge_frame();
        for (const HdrWorking working : {HdrWorking::acescct, HdrWorking::logc3}) {
            for (const HdrAuthoring authoring :
                 {HdrAuthoring::srgb_linear, HdrAuthoring::acescg, HdrAuthoring::acescct}) {
                check_exr(gpu, kernels, grays, "grays", working, authoring);
                check_exr(gpu, kernels, colors, "colors", working, authoring);
                check_exr(gpu, kernels, edges, "edges", working, authoring);
            }
            check_pq(gpu, kernels, grays, "grays", working);
            check_pq(gpu, kernels, colors, "colors", working);
            check_pq(gpu, kernels, edges, "edges", working);
            check_hlg(gpu, kernels, grays, "grays", working);
            check_hlg(gpu, kernels, colors, "colors", working);
            check_hlg(gpu, kernels, edges, "edges", working);
        }
        check_reference_white(gpu, kernels);
        check_refusals(gpu, kernels);
    });
}
