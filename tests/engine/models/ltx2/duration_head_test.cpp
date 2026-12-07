// LTX-2.5's duration head (duration_head.hpp) on synthetic heads written here, against a CPU
// reference in double: small widths over a few tokens of F16 and of F32 streams; the real head's
// widths (256 wide, 256 hidden) over 300 tokens; 4,000 tokens, near the kernels' most; the audio
// stream alone, at small widths and at the real head's over 1,024 tokens; a head under a longer
// prefix whose config names its heads; each prediction the same bits again. The
// frames rule on the reference's cases: the clamp before the grid's floor, one step up under the
// lower bound, bounds that hold no grid point, ties to even, a rational rate. Each refusal by its
// message: no head, two, a misshapen tensor, a config that disagrees, heads that do not divide
// the width, a tensor the head does not use, two query tokens; streams of another width or too
// many rows; seconds, rates and bounds out of range.
#include "engine/models/ltx2/duration_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"
#include "tests/engine/models/ltx2/duration_head_fixture.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"

namespace {

using namespace kinomtl;
using ltx2::DurationBounds;
using ltx2::DurationFrames;
using ltx2::DurationHead;
using runtime::DType;
using runtime::TensorData;
using test::Stored;
using test::thrown;
using Head = test::DurationHeadFixture;

// The head in double, as Apache Diffusers' LTX2DurationHead computes it: the log of the seconds.
double reference(const Head& head, const std::vector<double>& video, std::int64_t video_rows,
                 const std::vector<double>& audio, std::int64_t audio_rows) {
    const test::DurationSizes& s = head.sizes;
    const auto v = [&](std::string_view name) -> const std::vector<double>& {
        return head.values.find(name)->second.values;
    };
    const std::int64_t w = s.width, tokens = video_rows + audio_rows;
    std::vector<double> sequence(static_cast<std::size_t>(tokens * w));
    const auto project = [&](const std::vector<double>& x, std::int64_t rows, std::int64_t in,
                             std::string_view stream, std::int64_t first) {
        const std::vector<double>& weight = v(std::string(stream) + "_input_proj.weight");
        const std::vector<double>& bias = v(std::string(stream) + "_input_proj.bias");
        const std::vector<double>& embedding = v(std::string(stream) + "_modality_emb");
        for (std::int64_t r = 0; r < rows; ++r) {
            for (std::int64_t j = 0; j < w; ++j) {
                double sum = bias[static_cast<std::size_t>(j)];
                for (std::int64_t k = 0; k < in; ++k) {
                    sum += x[static_cast<std::size_t>(r * in + k)] *
                           weight[static_cast<std::size_t>(j * in + k)];
                }
                sequence[static_cast<std::size_t>((first + r) * w + j)] =
                    sum + embedding[static_cast<std::size_t>(j)];
            }
        }
    };
    project(video, video_rows, s.video_width, "video", 0);
    project(audio, audio_rows, s.audio_width, "audio", video_rows);
    const std::vector<double>& in_weight = v("attention_pooler.cross_attn.in_proj_weight");
    const std::vector<double>& in_bias = v("attention_pooler.cross_attn.in_proj_bias");
    const std::vector<double>& query = v("attention_pooler.query_tokens");
    // in_proj's row `row` applied to `x`.
    const auto in_proj = [&](std::int64_t row, std::span<const double> x) {
        double sum = in_bias[static_cast<std::size_t>(row)];
        for (std::int64_t k = 0; k < w; ++k) {
            sum +=
                in_weight[static_cast<std::size_t>(row * w + k)] * x[static_cast<std::size_t>(k)];
        }
        return sum;
    };
    std::vector<double> q(static_cast<std::size_t>(w));
    for (std::int64_t j = 0; j < w; ++j) {
        q[static_cast<std::size_t>(j)] = in_proj(j, query);
    }
    std::vector<double> keys(static_cast<std::size_t>(tokens * w));
    std::vector<double> values(keys.size());
    for (std::int64_t i = 0; i < tokens; ++i) {
        const std::span<const double> token = std::span<const double>(sequence).subspan(
            static_cast<std::size_t>(i * w), static_cast<std::size_t>(w));
        for (std::int64_t j = 0; j < w; ++j) {
            keys[static_cast<std::size_t>(i * w + j)] = in_proj(w + j, token);
            values[static_cast<std::size_t>(i * w + j)] = in_proj(2 * w + j, token);
        }
    }
    const std::int64_t head_width = w / s.heads;
    std::vector<double> pooled(static_cast<std::size_t>(w));
    std::vector<double> scores(static_cast<std::size_t>(tokens));
    for (std::int64_t h = 0; h < s.heads; ++h) {
        double largest = -INFINITY;
        for (std::int64_t i = 0; i < tokens; ++i) {
            double dot = 0.0;
            for (std::int64_t d = 0; d < head_width; ++d) {
                dot += q[static_cast<std::size_t>(h * head_width + d)] *
                       keys[static_cast<std::size_t>(i * w + h * head_width + d)];
            }
            scores[static_cast<std::size_t>(i)] = dot / std::sqrt(static_cast<double>(head_width));
            largest = std::max(largest, scores[static_cast<std::size_t>(i)]);
        }
        double total = 0.0;
        for (double& score : scores) {
            score = std::exp(score - largest);
            total += score;
        }
        for (std::int64_t d = 0; d < head_width; ++d) {
            double sum = 0.0;
            for (std::int64_t i = 0; i < tokens; ++i) {
                sum += scores[static_cast<std::size_t>(i)] *
                       values[static_cast<std::size_t>(i * w + h * head_width + d)];
            }
            pooled[static_cast<std::size_t>(h * head_width + d)] = sum / total;
        }
    }
    const auto layer = [](const std::vector<double>& weight, const std::vector<double>& bias,
                          const std::vector<double>& x, std::int64_t out) {
        const auto in = static_cast<std::int64_t>(x.size());
        std::vector<double> y(static_cast<std::size_t>(out));
        for (std::int64_t j = 0; j < out; ++j) {
            double sum = bias[static_cast<std::size_t>(j)];
            for (std::int64_t k = 0; k < in; ++k) {
                sum +=
                    weight[static_cast<std::size_t>(j * in + k)] * x[static_cast<std::size_t>(k)];
            }
            y[static_cast<std::size_t>(j)] = sum;
        }
        return y;
    };
    const std::vector<double> projected =
        layer(v("attention_pooler.cross_attn.out_proj.weight"),
              v("attention_pooler.cross_attn.out_proj.bias"), pooled, w);
    std::vector<double> hidden =
        layer(v("mlp_hidden.weight"), v("mlp_hidden.bias"), projected, s.hidden);
    for (double& x : hidden) {
        x = test::gelu_tanh(x);
    }
    return layer(v("mlp_out.weight"), v("mlp_out.bias"), hidden, 1)[0];
}

// A stream of `rows` normal values on the GPU, F16 or F32, and their exact doubles.
struct Stream {
    runtime::Buffer buffer;
    runtime::TensorView view;
    std::vector<double> values;
};

Stream make_stream(runtime::Gpu& gpu, DType dtype, std::int64_t rows, std::int64_t width,
                   std::uint64_t seed) {
    const auto count = static_cast<std::size_t>(rows * width);
    Stream stream;
    stream.buffer = gpu.new_buffer(count * runtime::dtype_size(dtype), runtime::Storage::shared,
                                   runtime::Residency::activations, "stream");
    const Stored stored = test::normal_values(count, 1.0f, DType::f16, seed);
    stream.values = stored.values;
    for (std::size_t i = 0; i < count; ++i) {
        if (dtype == DType::f16) {
            stream.buffer.bytes().store<std::uint16_t>(i, stored.bits[i]);
        } else {
            stream.buffer.bytes().store<float>(i, static_cast<float>(stored.values[i]));
        }
    }
    stream.view = runtime::view(stream.buffer, dtype, {rows, width});
    return stream;
}

// The head of `head`, written under `prefix`, against the reference over `video_rows` and
// `audio_rows` of `dtype`, its prediction the same bits again; with no video rows, of the audio
// stream alone, its video an empty view.
void check_prediction(runtime::Gpu& gpu, const test::TemporaryDirectory& directory,
                      const char* name, const Head& head, std::int64_t video_rows,
                      std::int64_t audio_rows, DType dtype, std::string_view prefix,
                      const std::map<std::string, std::string, std::less<>>& metadata = {}) {
    const std::vector<TensorData> tensors = test::duration_tensors(head, prefix);
    const runtime::SafetensorsFile file(test::write_duration_head(
        directory, std::string(name) + ".safetensors", tensors, metadata));
    // A family of its own, which the static list builds before the head is made: its making and
    // first prediction then build no product.
    const kernels::ProductKernels products(gpu);
    runtime::run_concurrently(DurationHead::pipeline_builds(gpu, products, file, dtype));
    const std::uint64_t built = runtime::pipeline_builds("product");
    DurationHead model(gpu, products, file);
    KINOMTL_EXPECT(model.config().width == head.sizes.width &&
                       model.config().heads == head.sizes.heads &&
                       model.config().hidden == head.sizes.hidden &&
                       model.config().video_width == head.sizes.video_width &&
                       model.config().audio_width == head.sizes.audio_width,
                   std::string(name) + ": the head's widths, from its shapes and config");
    const Stream video = video_rows > 0
                             ? make_stream(gpu, dtype, video_rows, head.sizes.video_width, 101)
                             : Stream{};
    const Stream audio = make_stream(gpu, dtype, audio_rows, head.sizes.audio_width, 102);
    const ltx2::DurationPrediction got = model.predict(video.view, audio.view);
    KINOMTL_EXPECT(runtime::pipeline_builds("product") == built,
                   std::string(name) +
                       ": after the static list, the head's making and "
                       "prediction build no product, " +
                       std::to_string(runtime::pipeline_builds("product") - built) + " built");
    const double exact = reference(head, video.values, video_rows, audio.values, audio_rows);
    std::print("{}: log seconds {:.9f}, reference {:.9f}, difference {:.3g}\n", name,
               got.log_seconds, exact, got.log_seconds - exact);
    KINOMTL_EXPECT(std::fabs(got.log_seconds - exact) <= 2e-5,
                   std::string(name) + ": the log of the seconds is the reference's");
    KINOMTL_EXPECT(std::fabs(got.seconds - std::exp(exact)) <= 2e-5 * std::exp(exact),
                   std::string(name) + ": the seconds are its exponential");
    const ltx2::DurationPrediction again = model.predict(video.view, audio.view);
    KINOMTL_EXPECT(again.log_seconds == got.log_seconds && again.seconds == got.seconds,
                   std::string(name) + ": a second prediction gives the same bits");
}

void check_predictions(runtime::Gpu& gpu, const test::TemporaryDirectory& directory) {
    const Head small = test::make_duration_head({48, 40, 32, 4, 24}, 1);
    check_prediction(gpu, directory, "small, F16 streams", small, 5, 3, DType::f16,
                     "duration_head.");
    check_prediction(gpu, directory, "small, F32 streams", small, 5, 3, DType::f32,
                     "duration_head.");
    check_prediction(gpu, directory, "the real head's widths",
                     test::make_duration_head({256, 128, 256, 4, 256}, 2), 200, 100, DType::f16,
                     "duration_head.");
    check_prediction(gpu, directory, "4,000 tokens",
                     test::make_duration_head({64, 32, 64, 4, 48}, 3), 3000, 1000, DType::f16,
                     "duration_head.");
    // The audio stream alone, as text to audio predicts: the sequence its tokens alone.
    check_prediction(gpu, directory, "the audio alone, F16", small, 0, 7, DType::f16,
                     "duration_head.");
    check_prediction(gpu, directory, "the audio alone at the real head's widths",
                     test::make_duration_head({256, 128, 256, 4, 256}, 5), 0, 1024, DType::f16,
                     "duration_head.");
    // Two heads of 16 that the config names, under a checkpoint's own prefix.
    check_prediction(gpu, directory, "a longer prefix, two heads",
                     test::make_duration_head({48, 40, 32, 2, 24}, 4), 4, 6, DType::f16,
                     "model.diffusion_model.duration_head.",
                     {{"config", R"({"transformer": {"cross_attention_dim": 48,
                                    "audio_cross_attention_dim": 40},
                                    "duration_head": {"num_pooler_heads": 2,
                                    "pooler_hidden_dim": 32, "num_queries": 1,
                                    "mlp_hidden_dim": 24}})"}});
}

// What reading the head of `tensors`, with `metadata`, throws, or "none".
std::string head_refusal(runtime::Gpu& gpu, const test::TemporaryDirectory& directory,
                         std::span<const TensorData> tensors,
                         const std::map<std::string, std::string, std::less<>>& metadata = {}) {
    static int written = 0;  // each file new, as write_safetensors replaces nothing
    const runtime::SafetensorsFile file(test::write_duration_head(
        directory, "refused_" + std::to_string(written++) + ".safetensors", tensors, metadata));
    const kernels::ProductKernels products(gpu);
    return thrown([&] { DurationHead head(gpu, products, file); });
}

void check_refusals(runtime::Gpu& gpu, const test::TemporaryDirectory& directory) {
    const Head head = test::make_duration_head({48, 40, 32, 4, 24}, 5);
    const std::vector<TensorData> good = test::duration_tensors(head, "duration_head.");
    const Stored one = test::normal_values(1, 1.0f, DType::bf16, 6);
    const Stored wide = test::normal_values(64, 1.0f, DType::bf16, 7);
    const auto expect = [](const std::string& problem, std::string_view message,
                           const std::string& what) {
        KINOMTL_EXPECT(problem.contains(message), what + ": " + problem);
    };
    {
        const TensorData other[] = {
            {"other.weight", DType::bf16, {1}, std::as_bytes(std::span(one.bits))}};
        expect(head_refusal(gpu, directory, other),
               "holds no duration head: no tensor duration_head.video_input_proj.weight",
               "a file without a head is refused");
    }
    {
        std::vector<TensorData> two = good;
        for (const TensorData& tensor : good) {
            two.push_back({"a." + tensor.name, tensor.dtype, tensor.shape, tensor.bytes});
        }
        const std::string problem = head_refusal(gpu, directory, two);
        expect(problem, "holds 2 duration heads, under ", "two heads are refused");
        expect(problem, "a.duration_head.", "the refusal names both prefixes");
    }
    {
        std::vector<TensorData> misshapen = good;
        for (TensorData& tensor : misshapen) {
            if (tensor.name == "duration_head.video_input_proj.bias") {
                tensor.shape = {64};
                tensor.bytes = std::as_bytes(std::span(wide.bits));
            }
        }
        expect(head_refusal(gpu, directory, misshapen), "duration_head.video_input_proj.bias",
               "a misshapen tensor is refused by name");
    }
    expect(head_refusal(gpu, directory, good,
                        {{"config", R"({"transformer": {"cross_attention_dim": 99}})"}}),
           "the config's cross_attention_dim is not the tensors' 48",
           "a config naming other widths is refused");
    expect(head_refusal(gpu, directory, good,
                        {{"config", R"({"duration_head": {"num_pooler_heads": 5}})"}}),
           "5 heads of a width of 32 do not give a head width dividing 256",
           "heads that do not divide the width are refused");
    {
        std::vector<TensorData> extra = good;
        extra.push_back(
            {"duration_head.extra", DType::bf16, {1}, std::as_bytes(std::span(one.bits))});
        expect(head_refusal(gpu, directory, extra),
               "the head does not use, such as duration_head.extra",
               "a tensor the head does not use is refused");
    }
    {
        std::vector<TensorData> queries = good;
        for (TensorData& tensor : queries) {
            if (tensor.name == "duration_head.attention_pooler.query_tokens") {
                tensor.shape = {2, 32};
                tensor.bytes = std::as_bytes(std::span(wide.bits));
            }
        }
        expect(head_refusal(gpu, directory, queries), "the head has 2 query tokens",
               "two query tokens are refused");
    }

    const runtime::SafetensorsFile file(
        test::write_duration_head(directory, "streams.safetensors", good));
    const kernels::ProductKernels products(gpu);
    DurationHead model(gpu, products, file);
    const Stream narrow = make_stream(gpu, DType::f16, 4, 47, 8);
    const Stream audio = make_stream(gpu, DType::f16, 4, 40, 9);
    expect(thrown([&] { (void)model.predict(narrow.view, audio.view); }),
           "the video stream must be dense F16 or F32 [rows, 48]",
           "a stream of another width is refused");
    const Stream long_video = make_stream(gpu, DType::f16, 4093, 48, 10);
    expect(thrown([&] { (void)model.predict(long_video.view, audio.view); }),
           "the streams' 4097 rows exceed the head's 4096", "too many rows are refused");
}

void check_frames() {
    const auto frames = [](double seconds, FrameRate rate, DurationBounds bounds = {}) {
        return ltx2::duration_frames(seconds, rate, bounds);
    };
    const auto is = [](const DurationFrames& got, std::int64_t count, bool clamped, bool outside) {
        return got.frames == count && got.clamped == clamped && got.outside == outside;
    };
    // The PyTorch oracle's 3.078125 s: 73 frames at 24 fps within the reference's bounds.
    KINOMTL_EXPECT(is(frames(3.078125, {24, 1}, {1.0, 20.0}), 73, false, false) &&
                       is(frames(3.078125, {24, 1}), 73, false, false),
                   "3.078125 s at 24 fps: 74 rounded, floored onto the grid at 73");
    KINOMTL_EXPECT(is(frames(0.5, {24, 1}), 25, true, false),
                   "under the lower bound: its 24 frames, floored to 17, one step up to 25");
    KINOMTL_EXPECT(is(frames(100.0, {24, 1}), 713, true, false),
                   "over the upper bound: its 720 frames floored to 713");
    KINOMTL_EXPECT(is(frames(1.01, {24, 1}, {1.0, 1.02}), 25, false, true),
                   "bounds of 24 frames to 24 hold no grid point: the nearer, 25");
    KINOMTL_EXPECT(is(frames(28.25, {2, 1}), 49, false, false),
                   "56.5 frames round to even, 56, floored to 49, not 57");
    KINOMTL_EXPECT(is(frames(5.0, {30000, 1001}), 145, false, false),
                   "5 s at 29.97 fps: 149.85 frames, 150, floored to 145");
    for (const double seconds : {std::nan(""), 0.0, -1.0, HUGE_VAL}) {
        KINOMTL_EXPECT(thrown([&] {
                           (void)frames(seconds, {24, 1});
                       }).contains("a predicted duration must be finite and positive"),
                       "a duration that is not finite and positive is refused");
    }
    KINOMTL_EXPECT(
        thrown([&] { (void)frames(2.0, {0, 1}); }).contains("the frame rate must be positive"),
        "a rate that is not positive is refused");
    for (const DurationBounds bounds :
         {DurationBounds{0.0, 30.0}, DurationBounds{5.0, 2.0}, DurationBounds{1.0, INFINITY}}) {
        KINOMTL_EXPECT(thrown([&] {
                           (void)frames(2.0, {24, 1}, bounds);
                       }).contains("the duration bounds must be finite, positive and ordered"),
                       "bounds that are not finite, positive and ordered are refused");
    }
}

}  // namespace

int main() {
    return test::run("duration_head", [] {
        runtime::Gpu gpu;
        const test::TemporaryDirectory directory;
        check_predictions(gpu, directory);
        check_refusals(gpu, directory);
        check_frames();
    });
}
