// `kinomtl-dev duration`: LTX-2.5's duration head on a prompt's text conditioning.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/usage.hpp"
#include "config/ltx2/options.hpp"
#include "dev/commands.hpp"
#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/duration_head.hpp"
#include "engine/models/ltx2/stations.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::dev {

namespace {

using runtime::DType;

constexpr std::string_view kArguments = "HEAD";
constexpr std::string_view kAbout =
    "Runs the duration head in HEAD, such as LTX-2.5's "
    "model_patches/ltx-2.5-duration-head-bf16.safetensors, on --input's text conditioning: a text "
    "station's video_encoding [1, rows, video width] and audio_encoding [1, rows, audio width], "
    "of any generation (generate's text conditioning, kinomtl-dev text); or with --oracle on "
    "the oracle streams, 7 rows of sin(0.007 i) and 5 of cos(0.011 i) over their elements "
    "in order, each rounded to BF16, on which PyTorch's BF16 head gives 3.078125 s. Reports the "
    "head's log of the seconds, the seconds, and the frames at --fps within the bounds.";

// Seconds read for `option`, finite.
double seconds_of(std::string_view option, std::string_view text) {
    const auto number = text::read_number_text(text::ascii_trim(text));
    if (!number || !std::isfinite(*number)) {
        throw cli::UsageError(std::string(option) + " takes seconds, a finite number, not " +
                              text::shown(text));
    }
    return *number;
}

std::vector<cli::Option> options(DurationArguments& a) {
    return {
        cli::path("--input", "STATION", "the text station to predict for", a.input),
        cli::flag("--oracle", "the oracle streams instead of a station", a.oracle),
        cli::value("--fps", "RATE", "the frame rate, such as 24 (the default) or 24000/1001",
                   [&a](std::string_view text) {
                       a.rate = config::ltx2::parse_frame_rate("--fps", text);
                   }),
        cli::value("--auto-duration-min", "SECONDS", "the lower bound (default 1)",
                   [&a](std::string_view text) {
                       a.bounds.min_seconds = seconds_of("--auto-duration-min", text);
                   }),
        cli::value("--auto-duration-max", "SECONDS", "the upper bound (default 30)",
                   [&a](std::string_view text) {
                       a.bounds.max_seconds = seconds_of("--auto-duration-max", text);
                   }),
    };
}

std::string help() {
    DurationArguments scratch;
    return cli::command_help("kinomtl-dev", "duration", kArguments, kAbout, options(scratch));
}

// An oracle stream: element i of `rows` rows of `width` the float of f(scale i), rounded to BF16,
// in F32.
runtime::Buffer oracle_stream(runtime::Gpu& gpu, std::int64_t rows, std::int64_t width,
                              double (*f)(double), float scale) {
    const auto count = static_cast<std::size_t>(rows * width);
    runtime::Buffer buffer = gpu.new_buffer(count * 4, runtime::Storage::shared,
                                            runtime::Residency::activations, "oracle stream");
    for (std::size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i) * scale;
        const auto value = static_cast<float>(f(static_cast<double>(x)));
        // BF16, to nearest even.
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
        const std::uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
        buffer.bytes().store<float>(i, std::bit_cast<float>(rounded));
    }
    return buffer;
}

int run(std::span<const std::string_view> arguments, Leftovers*) {
    const DurationArguments a = read_duration(arguments);
    runtime::Gpu gpu;
    const runtime::SafetensorsFile file(a.head);
    const kernels::ProductKernels products(gpu);
    // The head's pipelines, building while its weights read, as generate builds them while the
    // prompt encodes.
    runtime::PipelineBatch ahead(ltx2::DurationHead::pipeline_builds(
        gpu, products, file, a.oracle ? DType::f32 : DType::f16));
    ltx2::DurationHead head(gpu, products, file);
    const ltx2::DurationHeadConfig& c = head.config();
    ltx2::DurationPrediction prediction;
    std::int64_t video_rows = 0, audio_rows = 0;
    if (a.oracle) {
        video_rows = 7;
        audio_rows = 5;
        const runtime::Buffer video = oracle_stream(
            gpu, video_rows, c.video_width, [](double x) { return std::sin(x); }, 0.007f);
        const runtime::Buffer audio = oracle_stream(
            gpu, audio_rows, c.audio_width, [](double x) { return std::cos(x); }, 0.011f);
        prediction = head.predict(runtime::view(video, DType::f32, {video_rows, c.video_width}),
                                  runtime::view(audio, DType::f32, {audio_rows, c.audio_width}));
    } else {
        const runtime::SafetensorsFile station(a.input);
        const ltx2::TextConditioning text =
            ltx2::read_text_conditioning(gpu, station, c.video_width, c.audio_width);
        video_rows = audio_rows = text.rows;
        prediction =
            head.predict(runtime::view(text.video, DType::f16, {text.rows, c.video_width}),
                         runtime::view(text.audio, DType::f16, {text.rows, c.audio_width}));
    }
    const ltx2::DurationFrames frames = ltx2::duration_frames(prediction.seconds, a.rate, a.bounds);
    kinomtl::text::print(stdout,
                         "rows: {:d} video, {:d} audio\nlog_seconds: {:.9f}\nseconds: {:.9f}\n"
                         "frames: {:d}\nclamped: {}\noutside_bounds: {}\n",
                         static_cast<long long>(video_rows), static_cast<long long>(audio_rows),
                         prediction.log_seconds, prediction.seconds,
                         static_cast<long long>(frames.frames), frames.clamped, frames.outside);
    return 0;
}

}  // namespace

DurationArguments read_duration(std::span<const std::string_view> arguments) {
    DurationArguments a;
    const std::vector<std::string_view> positionals = cli::parse("duration", arguments, options(a));
    cli::expect_positionals("duration", positionals, {"HEAD"});
    a.head = std::string(positionals[0]);
    if (a.oracle == !a.input.empty()) {
        throw cli::UsageError("duration takes --input STATION or --oracle, one of them");
    }
    return a;
}

extern const Command kDuration{
    .name = "duration",
    .summary = "LTX-2.5's duration head on a text station",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
