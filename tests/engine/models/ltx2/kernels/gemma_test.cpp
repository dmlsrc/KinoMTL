// Gemma 4's kernels against exact results in double: the weighted RMSNorm from F32 and FP16 rows
// into FP16 and F32, at Gemma's 3,840 features and a row narrower than a simdgroup, and on rows so
// small that eps must enter the root; the post-norm that adds a normalized F32 row to the residual
// stream and scales the sum, F32 and FP16 streams, in place and not; the 49 states' normalization
// into the feature projection's layout, feature h of layer l at h * 49 + l, for both streams'
// scales, from F32 and FP16 states; and causal grouped-query attention at 256- and 512-wide heads,
// grouped two and four to one and not, with a sliding window shorter than the tokens, token counts
// that leave partial query blocks and key tiles, scores spread wide and narrow, and a single token.
// Each FP16 output lies within 1.125 half-spacings of the exact value plus what its FP32 arithmetic
// can add; F32 outputs within a few FP32 roundings. Attention rows past the tokens are left
// unwritten, and NaN queries there reach no other row.
#include "engine/models/ltx2/kernels/gemma.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;

constexpr float kEps = 1e-6f;
constexpr double kF32 = std::numeric_limits<float>::epsilon();

std::vector<double> normal(std::size_t count, double mean, double stddev, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<double> distribution(mean, stddev);
    std::vector<double> values(count);
    for (double& value : values) {
        value = distribution(generator);
    }
    return values;
}

// A shared buffer holding `values` in `dtype` (F32 or F16), which they become: the values are
// rounded to it in place, so the exact reference sees what the kernel reads.
Buffer upload(runtime::Gpu& gpu, std::vector<double>& values, DType dtype,
              const std::string& label) {
    Buffer buffer = gpu.new_buffer(std::max<std::size_t>(values.size() * dtype_size(dtype), 16),
                                   Storage::shared, Residency::activations, label);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (dtype == DType::f32) {
            const auto value = static_cast<float>(values[i]);
            buffer.bytes().store<float>(i, value);
            values[i] = value;
        } else {
            const auto value = static_cast<_Float16>(values[i]);
            buffer.bytes().store<_Float16>(i, value);
            values[i] = static_cast<double>(value);
        }
    }
    return buffer;
}

Buffer sentinel(runtime::Gpu& gpu, std::size_t count, DType dtype, const std::string& label) {
    Buffer buffer = gpu.new_buffer(std::max<std::size_t>(count * dtype_size(dtype), 16),
                                   Storage::shared, Residency::activations, label);
    for (std::size_t i = 0; i < count; ++i) {
        if (dtype == DType::f32) {
            buffer.bytes().store<float>(i, std::numeric_limits<float>::quiet_NaN());
        } else {
            buffer.bytes().store<_Float16>(i, test::fp16_nan());
        }
    }
    return buffer;
}

double read(const Buffer& buffer, DType dtype, std::size_t i) {
    if (dtype == DType::f32) {
        return static_cast<double>(buffer.bytes().load<float>(i));
    }
    return static_cast<double>(buffer.bytes().load<_Float16>(i));
}

// The rounding bound of a stored value: FP16's half-spacing with an eighth for FP32 arithmetic,
// or for F32 nothing beyond the arithmetic, which the caller adds.
double store_bound(double exact, DType dtype) {
    return dtype == DType::f16 ? test::kFp16Tolerance * test::fp16_half_spacing(exact) : 0.0;
}

using test::BoundAgreement;
using test::expect_agreement;

// Each row's 1 / sqrt(mean(x^2) + eps), in double.
std::vector<double> inverse_rms(const std::vector<double>& x, std::int64_t width) {
    std::vector<double> inverse(x.size() / static_cast<std::size_t>(width));
    for (std::size_t row = 0; row < inverse.size(); ++row) {
        double sum = 0.0;
        for (std::int64_t n = 0; n < width; ++n) {
            const double value = x[row * static_cast<std::size_t>(width) + n];
            sum += value * value;
        }
        inverse[row] = 1.0 / std::sqrt(sum / static_cast<double>(width) + kEps);
    }
    return inverse;
}

void check_norm(runtime::Gpu& gpu, std::int64_t rows, std::int64_t width, DType input, DType output,
                double stddev, std::uint64_t seed, const std::string& name) {
    const ltx2::GemmaNorm norm(gpu, static_cast<int>(width), input, output);
    std::vector<double> x =
        normal(static_cast<std::size_t>(rows * width), stddev < 1e-3 ? 0.0 : 0.5, stddev, seed);
    std::vector<double> w = normal(static_cast<std::size_t>(width), 1.0, 0.4, seed + 1);
    Buffer x_buffer = upload(gpu, x, input, name + " x");
    Buffer w_buffer = upload(gpu, w, DType::f32, name + " w");
    Buffer out = sentinel(gpu, x.size(), output, name + " out");
    runtime::CommandBuffer commands = gpu.begin("gemma test: " + name);
    norm.encode(commands, runtime::view(x_buffer, input, {rows, width}),
                runtime::view(w_buffer, DType::f32, {width}),
                runtime::view(out, output, {rows, width}), kEps);
    gpu.wait(gpu.commit(commands));
    const std::vector<double> inverse = inverse_rms(x, width);
    BoundAgreement agreement;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto columns = static_cast<std::size_t>(width);
        const double exact = x[i] * inverse[i / columns] * w[i % columns];
        // The F32 sum of squares, its root and two products: a few roundings of the result.
        agreement.add(i, read(out, output, i), exact,
                      store_bound(exact, output) + 32 * kF32 * std::fabs(exact) + 1e-30);
    }
    expect_agreement(agreement, name);
}

void check_residual_norm(runtime::Gpu& gpu, DType stream, bool in_place, float scale,
                         std::uint64_t seed, const std::string& name) {
    constexpr std::int64_t kRows = 5, kWidth = 3840;
    const ltx2::GemmaResidualNorm post(gpu, kWidth, stream);
    std::vector<double> y = normal(kRows * kWidth, 0.0, 60.0, seed);
    std::vector<double> r = normal(kRows * kWidth, 3.0, 25.0, seed + 1);
    std::vector<double> w = normal(kWidth, 0.6, 0.5, seed + 2);
    Buffer y_buffer = upload(gpu, y, DType::f32, name + " y");
    Buffer r_buffer = upload(gpu, r, stream, name + " residual");
    Buffer w_buffer = upload(gpu, w, DType::f32, name + " w");
    Buffer separate = sentinel(gpu, r.size(), stream, name + " out");
    const Buffer& out = in_place ? r_buffer : separate;
    runtime::CommandBuffer commands = gpu.begin("gemma test: " + name);
    post.encode(commands, runtime::view(y_buffer, DType::f32, {kRows, kWidth}),
                runtime::view(r_buffer, stream, {kRows, kWidth}),
                runtime::view(w_buffer, DType::f32, {kWidth}),
                runtime::view(out, stream, {kRows, kWidth}), kEps, scale);
    gpu.wait(gpu.commit(commands));
    const std::vector<double> inverse = inverse_rms(y, kWidth);
    BoundAgreement agreement;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double normalized = y[i] * inverse[i / kWidth] * w[i % kWidth];
        const double exact = (r[i] + normalized) * scale;
        const double arithmetic =
            32 * kF32 * (std::fabs(r[i]) + std::fabs(normalized)) * std::fabs(scale);
        agreement.add(i, read(out, stream, i), exact,
                      store_bound(exact, stream) + arithmetic + 1e-30);
    }
    expect_agreement(agreement, name);
}

void check_features(runtime::Gpu& gpu, DType dtype, std::uint64_t seed, const std::string& name) {
    constexpr std::int64_t kLayers = 49, kTokens = 3, kWidth = 3840;
    const ltx2::GemmaFeatures features(gpu, kWidth, dtype);
    // Each layer's states at a scale of its own, as Gemma's grow layer by layer.
    std::vector<double> states(kLayers * kTokens * kWidth);
    for (std::int64_t l = 0; l < kLayers; ++l) {
        const std::vector<double> layer =
            normal(kTokens * kWidth, 0.0, 1.0 + 4.0 * static_cast<double>(l), seed + l);
        std::copy(layer.begin(), layer.end(), states.begin() + l * kTokens * kWidth);
    }
    Buffer states_buffer = upload(gpu, states, dtype, name + " states");
    Buffer inverse_buffer = gpu.new_buffer(kLayers * kTokens * 4, Storage::shared,
                                           Residency::activations, name + " inverse");
    Buffer video = sentinel(gpu, kTokens * kWidth * kLayers, DType::f16, name + " video");
    Buffer audio = sentinel(gpu, kTokens * kWidth * kLayers, DType::f16, name + " audio");
    const float video_scale = static_cast<float>(std::sqrt(4096.0 / 3840.0));
    const float audio_scale = static_cast<float>(std::sqrt(2048.0 / 3840.0));
    runtime::CommandBuffer commands = gpu.begin("gemma test: " + name);
    features.encode(commands, runtime::view(states_buffer, dtype, {kLayers, kTokens, kWidth}),
                    runtime::view(inverse_buffer, DType::f32, {kLayers * kTokens}),
                    runtime::view(video, DType::f16, {kTokens, kWidth * kLayers}),
                    runtime::view(audio, DType::f16, {kTokens, kWidth * kLayers}), kEps,
                    video_scale, audio_scale);
    gpu.wait(gpu.commit(commands));
    const std::vector<double> inverse = inverse_rms(states, kWidth);
    BoundAgreement agreement;
    for (std::int64_t t = 0; t < kTokens; ++t) {
        for (std::int64_t h = 0; h < kWidth; ++h) {
            for (std::int64_t l = 0; l < kLayers; ++l) {
                const auto row = static_cast<std::size_t>(l * kTokens + t);
                const double normalized =
                    states[row * kWidth + static_cast<std::size_t>(h)] * inverse[row];
                const auto at = static_cast<std::size_t>((t * kWidth + h) * kLayers + l);
                for (const auto& [buffer, scale] :
                     {std::pair{&video, video_scale}, std::pair{&audio, audio_scale}}) {
                    const double exact = normalized * scale;
                    agreement.add(at, read(*buffer, DType::f16, at), exact,
                                  store_bound(exact, DType::f16) + 32 * kF32 * std::fabs(exact));
                }
            }
        }
    }
    expect_agreement(agreement, name);
}

struct AttentionCase {
    const char* name;
    int heads;
    int kv_heads;
    int head_dim;
    std::int64_t tokens;
    std::uint32_t window;
    float scale;
    double stddev;  // of the queries and keys, which spreads the scores
    std::uint64_t seed;
};

void check_attention(runtime::Gpu& gpu, const AttentionCase& c) {
    const ltx2::CausalAttention attention(gpu, c.heads, c.kv_heads, c.head_dim);
    const std::int64_t rows = ltx2::CausalAttention::padded_rows(c.tokens);
    const std::int64_t q_width = static_cast<std::int64_t>(c.heads) * c.head_dim;
    const std::int64_t kv_width = static_cast<std::int64_t>(c.kv_heads) * c.head_dim;
    std::vector<double> q = normal(static_cast<std::size_t>(rows * q_width), 0.0, c.stddev, c.seed);
    std::vector<double> k =
        normal(static_cast<std::size_t>(rows * kv_width), 0.0, c.stddev, c.seed + 1);
    std::vector<double> v = normal(static_cast<std::size_t>(rows * kv_width), 0.0, 1.0, c.seed + 2);
    // Past the tokens: NaN queries, which must reach no other row, and zero keys and values, as
    // the kernel requires.
    for (std::int64_t i = c.tokens * q_width; i < rows * q_width; ++i) {
        q[static_cast<std::size_t>(i)] = std::numeric_limits<double>::quiet_NaN();
    }
    for (std::int64_t i = c.tokens * kv_width; i < rows * kv_width; ++i) {
        k[static_cast<std::size_t>(i)] = 0.0;
        v[static_cast<std::size_t>(i)] = 0.0;
    }
    Buffer q_buffer = upload(gpu, q, DType::f16, std::string(c.name) + " q");
    Buffer k_buffer = upload(gpu, k, DType::f16, std::string(c.name) + " k");
    Buffer v_buffer = upload(gpu, v, DType::f16, std::string(c.name) + " v");
    Buffer out = sentinel(gpu, static_cast<std::size_t>(rows * q_width), DType::f16,
                          std::string(c.name) + " out");
    runtime::CommandBuffer commands = gpu.begin(std::string("gemma test: ") + c.name);
    attention.encode(commands, runtime::view(q_buffer, DType::f16, {rows, q_width}),
                     runtime::view(k_buffer, DType::f16, {rows, kv_width}),
                     runtime::view(v_buffer, DType::f16, {rows, kv_width}),
                     runtime::view(out, DType::f16, {rows, q_width}), c.tokens, c.window, c.scale);
    gpu.wait(gpu.commit(commands));

    BoundAgreement agreement;
    const int group = c.heads / c.kv_heads;
    for (int h = 0; h < c.heads; ++h) {
        const int kv = h / group;
        for (std::int64_t i = 0; i < c.tokens; ++i) {
            const std::int64_t first =
                std::max<std::int64_t>(0, i - static_cast<std::int64_t>(c.window) + 1);
            std::vector<double> p;
            double largest = -std::numeric_limits<double>::infinity();
            for (std::int64_t j = first; j <= i; ++j) {
                double score = 0.0;
                for (int d = 0; d < c.head_dim; ++d) {
                    score += q[static_cast<std::size_t>(i * q_width + h * c.head_dim + d)] *
                             k[static_cast<std::size_t>(j * kv_width + kv * c.head_dim + d)];
                }
                p.push_back(score * c.scale);
                largest = std::max(largest, p.back());
            }
            double total = 0.0;
            for (double& value : p) {
                value = std::exp(value - largest);
                total += value;
            }
            for (int d = 0; d < c.head_dim; ++d) {
                double exact = 0.0, magnitude = 0.0;
                for (std::int64_t j = first; j <= i; ++j) {
                    const double value =
                        v[static_cast<std::size_t>(j * kv_width + kv * c.head_dim + d)];
                    exact += p[static_cast<std::size_t>(j - first)] / total * value;
                    magnitude = std::max(magnitude, std::fabs(value));
                }
                const auto at = static_cast<std::size_t>(i * q_width + h * c.head_dim + d);
                // FP32 scores, softmax and sums move the result by far less than 1e-4 of the
                // largest value it mixes; an FP16 softmax or a misplaced term moves it by more.
                agreement.add(at, read(out, DType::f16, at), exact,
                              store_bound(exact, DType::f16) + 1e-4 * magnitude);
            }
        }
    }
    expect_agreement(agreement, c.name);
    bool untouched = true;
    for (std::int64_t i = c.tokens * q_width; i < rows * q_width; ++i) {
        untouched = untouched && std::isnan(read(out, DType::f16, static_cast<std::size_t>(i)));
    }
    KINOMTL_EXPECT(untouched, std::string(c.name) + ": a row past the tokens was written");
}

void check_padding_counts() {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    constexpr auto last_tile = maximum - 31;
    KINOMTL_EXPECT(ltx2::CausalAttention::padded_rows(0) == 0 &&
                       ltx2::CausalAttention::padded_rows(1) == 32 &&
                       ltx2::CausalAttention::padded_rows(32) == 32 &&
                       ltx2::CausalAttention::padded_rows(33) == 64,
                   "padding preserves empty and whole tiles and rounds partial tiles up");
    KINOMTL_EXPECT(ltx2::CausalAttention::padded_rows(last_tile) == last_tile &&
                       ltx2::CausalAttention::padded_rows(last_tile - 1) == last_tile,
                   "the last representable tile is admitted without overflowing ceil division");
    const auto refused = [](std::int64_t tokens) {
        try {
            ltx2::CausalAttention::padded_rows(tokens);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    KINOMTL_EXPECT(refused(-1) && refused(std::numeric_limits<std::int64_t>::min()),
                   "negative token counts are refused");
    KINOMTL_EXPECT(refused(last_tile + 1) && refused(maximum),
                   "a padded tile past signed 64 bits is refused before allocating rows");
}

void check_refusals(runtime::Gpu& gpu) {
    Buffer storage = gpu.new_buffer(256 * 1024, Storage::shared, Residency::activations,
                                    "gemma refusal storage");
    std::ranges::fill(storage.bytes().write(), std::byte{0});
    const auto refused = [&](auto&& encode) {
        // Never submit malformed views, even if a predicate regresses.
        runtime::CommandBuffer commands = gpu.begin("gemma refusal");
        try {
            encode(commands);
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    // Reuse the numerical tests' specializations, with one row for the norm admissions.
    const ltx2::GemmaNorm norm(gpu, 3840, DType::f32, DType::f16);
    const ltx2::GemmaResidualNorm post(gpu, 3840, DType::f32);
    const auto input = runtime::view(storage, DType::f32, {1, 3840});
    const auto residual = runtime::view(storage, DType::f32, {1, 3840}, 16384);
    const auto output = runtime::view(storage, DType::f32, {1, 3840}, 32768);
    const auto half_output = runtime::view(storage, DType::f16, {1, 3840}, 32768);
    const auto weight = runtime::view(storage, DType::f32, {3840}, 49152);
    auto strided_weight = runtime::view(storage, DType::f32, {7680}, 49152);
    strided_weight.shape[0] = 3840;
    strided_weight.strides[0] = 2;
    KINOMTL_EXPECT(!refused([&](runtime::CommandBuffer& c) {
        norm.encode(c, input, weight, half_output, kEps);
    }),
                   "a dense norm weight is admitted");
    KINOMTL_EXPECT(refused([&](runtime::CommandBuffer& c) {
                       norm.encode(c, input, strided_weight, half_output, kEps);
                   }),
                   "the norm refuses strided weights");
    KINOMTL_EXPECT(!refused([&](runtime::CommandBuffer& c) {
        post.encode(c, input, residual, weight, output, kEps, 1.0f);
    }),
                   "a dense residual-norm weight is admitted");
    KINOMTL_EXPECT(refused([&](runtime::CommandBuffer& c) {
                       post.encode(c, input, residual, strided_weight, output, kEps, 1.0f);
                   }),
                   "the residual norm refuses strided weights");

    const ltx2::GemmaFeatures features(gpu, 3840, DType::f32);
    const auto states = runtime::view(storage, DType::f32, {2, 2, 3840});
    const auto inverse = runtime::view(storage, DType::f32, {4}, 65540);
    const auto video = runtime::view(storage, DType::f16, {2, 7680}, 66560);
    const auto audio = runtime::view(storage, DType::f16, {2, 7680}, 99328);
    const auto inverse_refused = [&](const runtime::TensorView& values) {
        return refused([&](runtime::CommandBuffer& c) {
            features.encode(c, states, values, video, audio, kEps, 1.0f, 1.0f);
        });
    };
    KINOMTL_EXPECT(!inverse_refused(inverse), "the dense inverse RMS needs only F32 alignment");
    auto strided_inverse = runtime::view(storage, DType::f32, {8}, 65540);
    strided_inverse.shape[0] = 4;
    strided_inverse.strides[0] = 2;
    KINOMTL_EXPECT(inverse_refused(strided_inverse), "a strided inverse RMS is refused");
    KINOMTL_EXPECT(inverse_refused(runtime::view(storage, DType::f32, {4}, 65542)),
                   "the inverse RMS needs four-byte alignment");

    const ltx2::CausalAttention attention(gpu, 2, 1, 256);
    const std::array<std::size_t, 4> offsets{4, 65540, 98308, 131076};
    const std::array names{"queries", "keys", "values", "output"};
    const auto padded = [&](std::int64_t rows) {
        return std::array{runtime::view(storage, DType::f16, {rows, 512}, offsets[0]),
                          runtime::view(storage, DType::f16, {rows, 256}, offsets[1]),
                          runtime::view(storage, DType::f16, {rows, 256}, offsets[2]),
                          runtime::view(storage, DType::f16, {rows, 512}, offsets[3])};
    };
    const auto padding_refused = [&](const auto& views) {
        return refused([&](runtime::CommandBuffer& c) {
            attention.encode(c, views[0], views[1], views[2], views[3], 17, 32, 1.0f);
        });
    };
    KINOMTL_EXPECT(ltx2::CausalAttention::padded_rows(17) == 32,
                   "17 tokens need a whole 32-row key tile");
    KINOMTL_EXPECT(!padding_refused(padded(32)), "one complete padded tile is admitted");
    KINOMTL_EXPECT(!padding_refused(padded(64)), "extra padding is admitted");
    const auto valid = padded(32);
    for (std::size_t i = 0; i < valid.size(); ++i) {
        auto short_rows = valid;
        short_rows[i] = runtime::view(storage, DType::f16, {31, valid[i].dim(1)}, offsets[i]);
        KINOMTL_EXPECT(padding_refused(short_rows),
                       std::string(names[i]) + " cannot omit the last padding row");
    }
}

}  // namespace

int main() {
    return test::run("gemma", [] {
        check_padding_counts();
        runtime::Gpu gpu;
        check_norm(gpu, 6, 3840, DType::f32, DType::f16, 40.0, 1, "norm F32 to FP16");
        check_norm(gpu, 6, 3840, DType::f32, DType::f32, 400.0, 2, "norm F32 to F32");
        check_norm(gpu, 6, 3840, DType::f16, DType::f16, 3.0, 3, "norm FP16 to FP16");
        check_norm(gpu, 9, 20, DType::f32, DType::f16, 1.0, 4, "norm of 20 features");
        check_norm(gpu, 4, 3840, DType::f32, DType::f16, 3e-4, 15, "norm where eps dominates");
        check_residual_norm(gpu, DType::f32, false, 1.0f, 5, "post-norm, F32 stream");
        check_residual_norm(gpu, DType::f32, true, 0.375f, 6, "post-norm, F32 in place, scaled");
        check_residual_norm(gpu, DType::f16, true, 1.5f, 7, "post-norm, FP16 stream in place");
        check_features(gpu, DType::f32, 8, "features from F32 states");
        check_features(gpu, DType::f16, 9, "features from FP16 states");
        const AttentionCase cases[] = {
            {"attention 256, 4 heads over 2, 45 tokens", 4, 2, 256, 45, 1024, 1.0f, 0.3, 10},
            {"attention 256, window 20 of 70 tokens", 2, 2, 256, 70, 20, 0.0625f, 1.0, 11},
            {"attention 512, 4 heads over 1, 33 tokens", 4, 1, 512, 33, 0xffffffffu, 1.0f, 0.3, 12},
            {"attention 256, wide scores", 2, 1, 256, 9, 1024, 1.0f, 1.0, 13},
            {"attention 512, one token", 2, 1, 512, 1, 0xffffffffu, 1.0f, 0.3, 14},
        };
        for (const AttentionCase& c : cases) {
            check_attention(gpu, c);
        }
        check_refusals(gpu);
    });
}
