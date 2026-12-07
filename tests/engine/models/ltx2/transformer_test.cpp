// LTX's transformer block on a small checkpoint against the same block in double. The checkpoint
// has LTX-2.5's layout with heads of the widths LTX runs, 128 for the video and 64 for the audio
// and the A/V attentions; the step gives the two streams different noise levels, so each A/V gate
// must take the other stream's. The reference runs the block in order: AdaLN self-attention, the
// text cross-attention with the prompt modulation, the two A/V cross-attentions, each from the
// other stream as it was before, and the feed-forwards, with the timestep paths, Q/K norms and
// RoPE as LTX computes them, all in double. What the block adds to each stream's hidden state
// meets the oracle contract's measures against the exact addition with bounds of 2^-8, so the
// residual cannot hide a branch's error. With rank-26 on, the default, a step of at least
// Rank26FeedForward::kMinRows video tokens runs the video feed-forward on the rank-26 kernels,
// and the block adds what the dense block adds within the same bounds; a step with fewer runs
// the dense block to the bit; both over F32 hidden states, the default. Sparse video
// self-attention that routes every key block adds what the dense block adds within the same
// bounds; a block among its dense layers runs dense to the bit (check_sparse). Over F32 hidden
// states the block's addition meets the same bounds as over FP16 ones, which round after every
// branch, and comes closer to the exact one. With a barrier before every dispatch, a debug mode,
// block 0 gives its outputs to the bit, as a missing barrier that read nearly right stale values
// would not. Temporal coherence's gain on the video self-attention meets the same bounds against
// the reference block with its own gain, and keeps the conditioning tokens' bits with keep
// (check_coherence).
#include "engine/models/ltx2/transformer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/models/ltx2/coherence_reference.hpp"
#include "tests/engine/models/ltx2/layer_reference.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"
#include "tests/support/oracle_contract.hpp"

namespace {

using namespace kinomtl;
using ltx2::StreamStage;
using ltx2::StreamStep;
using ltx2::Transformer;
using ltx2::TransformerConfig;
using ltx2::TransformerOptions;
using ltx2::TransformerShape;
using ltx2::TransformerWeights;
using runtime::Buffer;
using runtime::DType;
using test::gelu_tanh;
using test::silu;
using test::upload;
using Values = std::vector<double>;

// Heads 128 wide for the video, 64 for the audio, as LTX's are.
constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 1};
constexpr double kEps = 1e-6;

using test::fp16;

struct Reference {
    const test::Checkpoint& checkpoint;

    const Values& values(const std::string& name) const { return checkpoint.values.at(name); }

    // x W^T + b over `rows` rows, W rounded to FP16 as the bind keeps it.
    Values linear(const Values& x, std::int64_t rows, const std::string& name) const {
        const auto bias = checkpoint.values.find(name + ".bias");
        return test::linear_fp16(x, rows, values(name + ".weight"),
                                 bias == checkpoint.values.end() ? nullptr : &bias->second);
    }

    // An AdaLN path's embedded timestep at t: linear_2(silu(linear_1(sinusoid))).
    Values embedded(const std::string& adaln, double t) const {
        const int half = kSizes.timestep / 2;
        Values features(static_cast<std::size_t>(kSizes.timestep));
        for (int i = 0; i < half; ++i) {
            const double argument = t * std::exp(-std::log(10000.0) * i / half);
            features[static_cast<std::size_t>(i)] = std::cos(argument);
            features[static_cast<std::size_t>(half + i)] = std::sin(argument);
        }
        const std::string p = test::kLtxPrefix + adaln + ".";
        Values hidden = linear(features, 1, p + "emb.timestep_embedder.linear_1");
        for (double& value : hidden) {
            value = silu(value);
        }
        return linear(hidden, 1, p + "emb.timestep_embedder.linear_2");
    }

    // A table's rows plus an AdaLN timestep path at timestep t, the path being
    // linear(silu(embedded)) over `first` onward of its rows.
    Values rows(const std::string& table, std::int64_t table_first, std::int64_t count,
                const std::string& adaln, double t, std::int64_t width) const {
        Values activated = embedded(adaln, t);
        for (double& value : activated) {
            value = silu(value);
        }
        const std::string p = test::kLtxPrefix + adaln + ".";
        const Values modulation = linear(activated, 1, p + "linear");
        const Values& base = values(table);
        Values out(static_cast<std::size_t>(count * width));
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = base[static_cast<std::size_t>(table_first * width) + i] + modulation[i];
        }
        return out;
    }
};

// RMSNorm over rows of `width`, times the weight's FP16 values when there is one.
Values rms(const Values& x, std::int64_t width, const Values* weight) {
    return test::rms_rows(x, width, kEps, weight, 0.0, true);
}

// Modulation rows, [count, width], for each of a step's timesteps, and the timestep each token
// reads: every token the first when `token` is empty, a uniform step.
struct TimestepRows {
    std::vector<Values> sets;
    std::vector<int> token;

    const Values& of(std::size_t t) const {
        return sets[token.empty() ? 0 : static_cast<std::size_t>(token[t])];
    }
};

// x * (1 + scale) + shift over rows of `width`, scale and shift rows `scale` and `shift` of each
// token's timestep's rows.
Values modulate(const Values& x, std::int64_t width, const TimestepRows& rows, int scale,
                int shift) {
    Values y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto n = static_cast<std::int64_t>(i) % width;
        const Values& r = rows.of(i / static_cast<std::size_t>(width));
        y[i] = x[i] * (1.0 + r[static_cast<std::size_t>(scale * width + n)]) +
               r[static_cast<std::size_t>(shift * width + n)];
    }
    return y;
}

// x += y * gate, the gate row `gate` of each token's timestep's rows.
void add_gated(Values& x, const Values& y, std::int64_t width, const TimestepRows& rows, int gate) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto n = static_cast<std::int64_t>(i) % width;
        x[i] += y[i] * rows.of(i / static_cast<std::size_t>(
                                       width))[static_cast<std::size_t>(gate * width + n)];
    }
}

// Split RoPE angles: each token's scaled positions, `stride` apart, `axes` of them read, and the
// frequency grid theta^(i / (count - 1)) * pi / 2 for dim features.
struct Rope {
    const Values* positions = nullptr;  // null: no rotation
    int stride = 0;
    int axes = 0;
    Values grid;
    int padding = 0;
};

Rope rope(const Values& positions, int stride, int axes, int dim) {
    Rope r;
    r.positions = &positions;
    r.stride = stride;
    r.axes = axes;
    const int count = dim / (2 * axes);
    for (int i = 0; i < count; ++i) {
        const double exponent = count == 1 ? 0.0 : static_cast<double>(i) / (count - 1);
        r.grid.push_back(std::pow(10000.0, exponent) * M_PI / 2.0);
    }
    r.padding = dim / 2 - count * axes;
    return r;
}

void rotate(Values& x, std::int64_t rows, int heads, int head_dim, const Rope& r) {
    if (r.positions == nullptr) {
        return;
    }
    const int half = head_dim / 2;
    for (std::int64_t t = 0; t < rows; ++t) {
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < half; ++i) {
                const int k = h * half + i;
                if (k < r.padding) {
                    continue;
                }
                const int m = k - r.padding;
                const double angle =
                    (*r.positions)[static_cast<std::size_t>(t * r.stride + m % r.axes)] *
                    r.grid[static_cast<std::size_t>(m / r.axes)];
                const auto first = static_cast<std::size_t>((t * heads + h) * head_dim + i);
                const auto second = first + static_cast<std::size_t>(half);
                const double a = x[first], b = x[second];
                x[first] = a * std::cos(angle) - b * std::sin(angle);
                x[second] = a * std::sin(angle) + b * std::cos(angle);
            }
        }
    }
}

// An attention module: queries and head gates from `query`, keys and values from `source`, the
// head gates 2 * sigmoid of each head's logit applied before to_out; with `rotated_q` and
// `rotated_k`, the queries and keys after their norm and RoPE there.
Values attend(const Reference& ref, const std::string& prefix, const Values& query,
              std::int64_t query_tokens, const Values& source, std::int64_t source_tokens,
              int heads, int head_dim, const Rope& query_rope, const Rope& key_rope,
              Values* rotated_q = nullptr, Values* rotated_k = nullptr) {
    const int inner = heads * head_dim;
    const Values logits = ref.linear(query, query_tokens, prefix + "to_gate_logits");
    Values q = rms(ref.linear(query, query_tokens, prefix + "to_q"), inner,
                   &ref.values(prefix + "q_norm.weight"));
    Values k = rms(ref.linear(source, source_tokens, prefix + "to_k"), inner,
                   &ref.values(prefix + "k_norm.weight"));
    const Values v = ref.linear(source, source_tokens, prefix + "to_v");
    rotate(q, query_tokens, heads, head_dim, query_rope);
    rotate(k, source_tokens, heads, head_dim, key_rope);
    if (rotated_q != nullptr && rotated_k != nullptr) {
        *rotated_q = q;
        *rotated_k = k;
    }
    Values out(static_cast<std::size_t>(query_tokens * inner));
    Values scores(static_cast<std::size_t>(source_tokens));
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    for (int h = 0; h < heads; ++h) {
        for (std::int64_t t = 0; t < query_tokens; ++t) {
            double largest = -std::numeric_limits<double>::infinity();
            for (std::int64_t j = 0; j < source_tokens; ++j) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q[static_cast<std::size_t>(t * inner + h * head_dim + d)] *
                           k[static_cast<std::size_t>(j * inner + h * head_dim + d)];
                }
                scores[static_cast<std::size_t>(j)] = dot * scale;
                largest = std::max(largest, dot * scale);
            }
            double total = 0.0;
            for (double& score : scores) {
                score = std::exp(score - largest);
                total += score;
            }
            const double gate =
                2.0 / (1.0 + std::exp(-logits[static_cast<std::size_t>(t * heads + h)]));
            for (int d = 0; d < head_dim; ++d) {
                double sum = 0.0;
                for (std::int64_t j = 0; j < source_tokens; ++j) {
                    sum += scores[static_cast<std::size_t>(j)] *
                           v[static_cast<std::size_t>(j * inner + h * head_dim + d)];
                }
                out[static_cast<std::size_t>(t * inner + h * head_dim + d)] = sum / total * gate;
            }
        }
    }
    return ref.linear(out, query_tokens, prefix + "to_out.0");
}

// One stream of the reference block.
struct StreamReference {
    std::string attention;  // "" or "audio_"
    std::string ff;         // "ff." or "audio_ff."
    std::int64_t width = 0;
    int heads = 0;
    int head_dim = 0;
    std::int64_t tokens = 0;
    std::int64_t context_tokens = 0;
    Values x, context, positions;
    int axes = 0;
    // [9, width], [2, width] and [5, width] for each timestep: the prompt's only for sigma's, and
    // the A/V rows' gate the other stream's in every one.
    TimestepRows rows, prompt, av;
};

// A step's temporal coherence in the reference: its tau, its window (0 for the whole clip), the
// grid it measures, and for each timestep whether its tokens take the gain; and the CFI and the
// gain the reference finds from its own queries and keys.
struct RefCoherence {
    double tau = 0.0;
    std::int64_t window = 0;
    std::int64_t frames = 0;
    std::int64_t positions = 0;
    std::vector<bool> scaled;
    double cfi = 0.0;
    double gain = 1.0;
};

void self_and_text(const Reference& ref, StreamReference& s, const std::string& block,
                   RefCoherence* coherence = nullptr) {
    const Rope self = rope(s.positions, s.axes, s.axes, static_cast<int>(s.width));
    Values n = modulate(rms(s.x, s.width, nullptr), s.width, s.rows, 1, 0);
    Values q, k;
    const Values update = attend(
        ref, block + s.attention + "attn1.", n, s.tokens, n, s.tokens, s.heads, s.head_dim, self,
        self, coherence != nullptr ? &q : nullptr, coherence != nullptr ? &k : nullptr);
    if (coherence == nullptr) {
        add_gated(s.x, update, s.width, s.rows, 2);
    } else {
        // The gain on the update of each token whose timestep takes it.
        const std::vector<double> partials = test::coherence_partials(
            std::span<const double>(q), std::span<const double>(k), s.heads, s.head_dim,
            coherence->frames, coherence->positions, coherence->window);
        coherence->cfi = test::coherence_cfi(partials, coherence->frames);
        coherence->gain = test::coherence_gain(coherence->tau, coherence->window, coherence->frames,
                                               coherence->cfi);
        for (std::size_t i = 0; i < s.x.size(); ++i) {
            const std::size_t token = i / static_cast<std::size_t>(s.width);
            const auto n_at = static_cast<std::int64_t>(i) % s.width;
            const int timestep = s.rows.token.empty() ? 0 : s.rows.token[token];
            const double gain =
                coherence->scaled[static_cast<std::size_t>(timestep)] ? coherence->gain : 1.0;
            s.x[i] +=
                update[i] * gain * s.rows.of(token)[static_cast<std::size_t>(2 * s.width + n_at)];
        }
    }
    n = modulate(rms(s.x, s.width, nullptr), s.width, s.rows, 7, 6);
    const Values context = modulate(s.context, s.width, s.prompt, 1, 0);
    add_gated(s.x,
              attend(ref, block + s.attention + "attn2.", n, s.tokens, context, s.context_tokens,
                     s.heads, s.head_dim, {}, {}),
              s.width, s.rows, 8);
}

void av(const Reference& ref, StreamReference& v, StreamReference& a, const std::string& block) {
    const int inner = a.heads * a.head_dim;
    const Rope video_time = rope(v.positions, v.axes, 1, inner);
    const Rope audio_time = rope(a.positions, a.axes, 1, inner);
    const Values video_norm = rms(v.x, v.width, nullptr);
    const Values audio_norm = rms(a.x, a.width, nullptr);
    const Values a2v =
        attend(ref, block + "audio_to_video_attn.", modulate(video_norm, v.width, v.av, 0, 1),
               v.tokens, modulate(audio_norm, a.width, a.av, 0, 1), a.tokens, a.heads, a.head_dim,
               video_time, audio_time);
    const Values v2a =
        attend(ref, block + "video_to_audio_attn.", modulate(audio_norm, a.width, a.av, 2, 3),
               a.tokens, modulate(video_norm, v.width, v.av, 2, 3), v.tokens, a.heads, a.head_dim,
               audio_time, video_time);
    add_gated(v.x, a2v, v.width, v.av, 4);
    add_gated(a.x, v2a, a.width, a.av, 4);
}

void feed_forward(const Reference& ref, StreamReference& s, const std::string& block) {
    const Values n = modulate(rms(s.x, s.width, nullptr), s.width, s.rows, 4, 3);
    Values inner = ref.linear(n, s.tokens, block + s.ff + "net.0.proj");
    for (double& value : inner) {
        value = gelu_tanh(value);
    }
    add_gated(s.x, ref.linear(inner, s.tokens, block + s.ff + "net.2"), s.width, s.rows, 5);
}

// The oracle contract's measures of a candidate against a reference.
using test::contract_measures;
using test::expect_contract;

// The positions of a frames x height x width latent grid of video tokens, 25 fps, with LTX's
// causal first frame: [3, tokens, 2], each token's start and end on each axis.
std::vector<float> video_grid(std::int64_t frames, std::int64_t height, std::int64_t width) {
    const std::int64_t tokens = frames * height * width;
    std::vector<float> bounds(static_cast<std::size_t>(3 * tokens * 2));
    for (std::int64_t f = 0, t = 0; f < frames; ++f) {
        for (std::int64_t h = 0; h < height; ++h) {
            for (std::int64_t w = 0; w < width; ++w, ++t) {
                const auto at = [&](int axis) {
                    return static_cast<std::size_t>((axis * tokens + t) * 2);
                };
                // Latent frame f spans pixel frames 8f - 7 to 8f + 1, the first from 0.
                bounds[at(0)] = static_cast<float>(std::max<std::int64_t>(f * 8 - 7, 0)) / 25.0f;
                bounds[at(0) + 1] = static_cast<float>(f * 8 + 1) / 25.0f;
                bounds[at(1)] = static_cast<float>(h * 32);
                bounds[at(1) + 1] = static_cast<float>((h + 1) * 32);
                bounds[at(2)] = static_cast<float>(w * 32);
                bounds[at(2) + 1] = static_cast<float>((w + 1) * 32);
            }
        }
    }
    return bounds;
}

// The positions of audio tokens 40 ms apart, [1, tokens, 2].
std::vector<float> audio_times(std::int64_t tokens) {
    std::vector<float> bounds(static_cast<std::size_t>(tokens * 2));
    for (std::int64_t t = 0; t < tokens; ++t) {
        bounds[static_cast<std::size_t>(t * 2)] = static_cast<float>(t) * 0.04f;
        bounds[static_cast<std::size_t>(t * 2 + 1)] = static_cast<float>(t + 1) * 0.04f;
    }
    return bounds;
}

Values doubles(const std::vector<_Float16>& values) { return Values(values.begin(), values.end()); }

// Scaled positions, [tokens, axes]: 2 * middle / max_position - 1 on each axis.
Values scaled(const std::vector<float>& bounds, int axes, std::span<const int> max_pos) {
    const auto tokens = static_cast<std::int64_t>(bounds.size()) / (2 * axes);
    Values out(static_cast<std::size_t>(tokens * axes));
    for (int a = 0; a < axes; ++a) {
        for (std::int64_t t = 0; t < tokens; ++t) {
            const auto at = static_cast<std::size_t>((a * tokens + t) * 2);
            const double middle =
                (static_cast<double>(bounds[at]) + static_cast<double>(bounds[at + 1])) / 2.0;
            out[static_cast<std::size_t>(t * axes + a)] = 2.0 * middle / max_pos[a] - 1.0;
        }
    }
    return out;
}

// F16 values written into a stream's hidden states, F32 or F16.
void write_hidden(const runtime::Signal& hidden, const std::vector<_Float16>& values) {
    if (hidden.dtype == DType::f32) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            hidden.host.store<float>(i, static_cast<float>(values[i]));
        }
    } else {
        hidden.host.copy_from(std::as_bytes(std::span(values)));
    }
}

// The first `count` of a stream's hidden states, F32 or F16, as floats.
std::vector<float> read_hidden(const runtime::Signal& hidden, std::size_t count) {
    std::vector<float> out(count);
    if (hidden.dtype == DType::f32) {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = hidden.host.load<float>(i);
        }
    } else {
        const auto in = hidden.host.values<_Float16>();
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = static_cast<float>(in[i]);
        }
    }
    return out;
}

// What block 0 leaves in each stream's hidden state, from the same inputs, for a step whose video
// is a frames x height x width grid; with `profile`, the pipelines of the block's dispatches. With
// `sparse`, the step's video self-attention is sparse, routed along the grid's order.
struct BlockRun {
    std::vector<float> video;
    std::vector<float> audio;
    Values video_added;  // what the block added to the video, so a comparison sees the branches
    Values audio_added;
    std::vector<std::string> pipelines;
};

BlockRun run_block(runtime::Gpu& gpu, Transformer& transformer, const Buffer& video_context,
                   const Buffer& audio_context, std::int64_t frames, std::int64_t height,
                   std::int64_t width, std::int64_t audio_tokens, std::int64_t context,
                   bool profile, const ltx2::SparseStep* sparse = nullptr,
                   StreamStage video_layout = {}) {
    const std::int64_t video_tokens = frames * height * width;
    const std::vector<float> video_bounds = video_grid(frames, height, width);
    const std::vector<float> audio_bounds = audio_times(audio_tokens);
    video_layout.positions = video_bounds;
    transformer.begin_stage(video_layout, StreamStage{audio_bounds});
    if (!video_layout.self_attention_biases.empty()) {
        gpu.set_dispatch_timing(profile);
    }
    runtime::CommandBuffer step = gpu.begin("transformer test: block step");
    if (sparse != nullptr) {
        transformer.encode_sparse_order(step, {frames, height, width}, video_tokens,
                                        sparse->refinement);
    }
    StreamStep video{0.8f, runtime::view(video_context, DType::f16, {context, kSizes.video})};
    video.sparse = sparse;
    transformer.encode_step(
        step, video,
        StreamStep{0.55f, runtime::view(audio_context, DType::f16, {context, kSizes.audio})});
    if (!video_layout.self_attention_biases.empty()) {
        transformer.encode_stage_attention_biases(step);
    }
    gpu.wait(gpu.commit(step));
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(video_tokens * kSizes.video), 0.0f, 1.0f, 85);
    const std::vector<_Float16> audio_x =
        test::normal_f16(static_cast<std::size_t>(audio_tokens * kSizes.audio), 0.0f, 1.0f, 86);
    write_hidden(transformer.video(), video_x);
    write_hidden(transformer.audio(), audio_x);
    gpu.set_dispatch_timing(profile);
    runtime::CommandBuffer block = gpu.begin("transformer test: block 0");
    transformer.encode_block(block, 0);
    gpu.wait(gpu.commit(block));
    BlockRun run;
    for (const runtime::DispatchTiming& timing : gpu.take_dispatch_timings()) {
        run.pipelines.push_back(timing.pipeline);
    }
    gpu.set_dispatch_timing(false);
    run.video = read_hidden(transformer.video(), video_x.size());
    run.audio = read_hidden(transformer.audio(), audio_x.size());
    run.video_added.resize(video_x.size());
    for (std::size_t i = 0; i < video_x.size(); ++i) {
        run.video_added[i] = static_cast<double>(run.video[i]) - static_cast<double>(video_x[i]);
    }
    run.audio_added.resize(audio_x.size());
    for (std::size_t i = 0; i < audio_x.size(); ++i) {
        run.audio_added[i] = static_cast<double>(run.audio[i]) - static_cast<double>(audio_x[i]);
    }
    return run;
}

// How many dispatches of `pipelines` ran a kernel whose name holds `name`.
std::int64_t dispatches(const std::vector<std::string>& pipelines, const char* name) {
    return std::count_if(pipelines.begin(), pipelines.end(), [&](const std::string& pipeline) {
        return pipeline.find(name) != std::string::npos;
    });
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return std::ranges::equal(std::as_bytes(std::span(a)), std::as_bytes(std::span(b)));
}

// A transformer that can run multiple boosts still uses the original rectangle pipeline
// for one. Several boosts expand on the GPU once and dispatch the new video self-attention.
void check_self_attention_biases(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                                 const TransformerWeights& weights, const Buffer& video_context,
                                 const Buffer& audio_context, std::int64_t audio_tokens,
                                 std::int64_t context) {
    const TransformerShape shape{70, audio_tokens, context, context};
    Transformer single(gpu, kernels, weights, shape, {.self_attention_bias = true});
    Transformer both(gpu, kernels, weights, shape,
                     {.self_attention_bias = true, .self_attention_biases = true});
    const ltx2::SelfAttentionBias first{{3, 38}, {43, 8}, 3.3f};
    const ltx2::SelfAttentionBias second{{3, 38}, {57, 13}, -2.25f};
    const ltx2::SelfAttentionBias biases[] = {second, first};
    const auto run = [&](Transformer& transformer, const StreamStage& layout) {
        return run_block(gpu, transformer, video_context, audio_context, 1, 5, 14, audio_tokens,
                         context, true, nullptr, layout);
    };
    const StreamStage one{.self_attention_bias = first};
    const BlockRun legacy = run(single, one);
    const BlockRun multi = run(both, {.self_attention_biases = biases});
    KINOMTL_EXPECT(dispatches(multi.pipelines, "dense_attention_expand_key_biases") == 1 &&
                       dispatches(multi.pipelines, "dense_attention_query_key_biases_128") == 1,
                   "the stage expands its biases once and uses the new video attention pipeline");
    KINOMTL_EXPECT(!same_bits(multi.video, legacy.video),
                   "the second key range changes the block's video output");
    const BlockRun after = run(both, one);
    KINOMTL_EXPECT(dispatches(after.pipelines, "dense_attention_expand_key_biases") == 0 &&
                       dispatches(after.pipelines, "dense_attention_query_key_biases") == 0 &&
                       same_bits(after.video, legacy.video) && same_bits(after.audio, legacy.audio),
                   "one boost after a multi-boost stage keeps the original pipeline and bits");
}

bool ran_rank26(const BlockRun& run) {
    return std::any_of(run.pipelines.begin(), run.pipelines.end(), [](const std::string& name) {
        return name.find("kinomtl_rank26_") != std::string::npos;
    });
}

// Rank-26 on (the default) against off, on the same weights and inputs. A 3 x 7 x 25 grid, 525
// video tokens, above the floor and odd, so the one chunk has a missing row: the video feed-forward
// runs on the rank-26 kernels and the block's video addition meets the contract's measures
// against the dense block's, while the audio, always dense, matches it to the bit. A 1 x 7 x 73
// grid, 511 tokens, just below the floor: the dense block to the bit, through the hidden rows the
// rank-26 transformer keeps for steps that size.
void check_rank26(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                  const TransformerWeights& weights, const Buffer& video_context,
                  const Buffer& audio_context, std::int64_t audio_tokens, std::int64_t context) {
    const TransformerShape shape{525, audio_tokens, context, context};
    Transformer on(gpu, kernels, weights, shape);
    Transformer off(gpu, kernels, weights, shape, TransformerOptions{.rank26_feed_forward = false});
    KINOMTL_EXPECT(on.rank26_feed_forward() && !off.rank26_feed_forward(),
                   "rank-26 is set up by default and not with it off");

    const BlockRun fast =
        run_block(gpu, on, video_context, audio_context, 3, 7, 25, audio_tokens, context, true);
    const BlockRun dense =
        run_block(gpu, off, video_context, audio_context, 3, 7, 25, audio_tokens, context, true);
    KINOMTL_EXPECT(ran_rank26(fast) && !ran_rank26(dense),
                   "525 tokens run the rank-26 kernels with rank-26 on, and only then");
    expect_contract(fast.video_added, dense.video_added,
                    "block 0 at 525 tokens, rank-26 against dense, video");
    KINOMTL_EXPECT(same_bits(fast.audio, dense.audio), "the audio feed-forward stays dense");

    const BlockRun below =
        run_block(gpu, on, video_context, audio_context, 1, 7, 73, audio_tokens, context, true);
    const BlockRun below_dense =
        run_block(gpu, off, video_context, audio_context, 1, 7, 73, audio_tokens, context, false);
    KINOMTL_EXPECT(!ran_rank26(below) && same_bits(below.video, below_dense.video) &&
                       same_bits(below.audio, below_dense.audio),
                   "511 tokens run the dense block, to the bit");
}

// A transformer builds the product pipelines its forwards run ahead of them: with its own
// product family, rank-26 feed-forward and projections on, and three stages, 4,096 and 525 video
// tokens (rank-26 layouts 102 and 012, the feed-forward at its floor) and 4,096 under a mask that
// runs the gated products on runs of 300 tokens, below rank-26's floor, and 3,796, a whole forward
// of each stage after the pipeline_builds() jobs ran builds no pipeline.
void check_builds_ahead(runtime::Gpu& gpu, const TransformerWeights& weights,
                        const Buffer& video_context, const Buffer& audio_context,
                        std::int64_t audio_tokens, std::int64_t context) {
    const kernels::ProductKernels own(gpu);
    Transformer transformer(gpu, own, weights,
                            TransformerShape{4096, audio_tokens, context, context, 2},
                            TransformerOptions{.rank26_projections = true});
    std::vector<float> mask(4096, 1.0f);
    std::fill(mask.begin(), mask.begin() + 300, 0.5f);
    struct Stage {
        std::array<std::int64_t, 3> grid;
        std::span<const float> mask;
    };
    const std::array<Stage, 3> runs = {{{{4, 32, 32}, {}}, {{3, 7, 25}, {}}, {{4, 32, 32}, mask}}};
    std::vector<ltx2::StageRows> stages;
    for (const Stage& stage : runs) {
        stages.push_back({stage.grid[0] * stage.grid[1] * stage.grid[2], audio_tokens, context,
                          context, ltx2::mask_runs(stage.mask)});
    }
    runtime::run_concurrently(transformer.pipeline_builds(stages));
    const std::uint64_t built = runtime::pipeline_builds();
    for (const Stage& stage : runs) {
        const auto [frames, height, width] = stage.grid;
        const std::int64_t tokens = frames * height * width;
        const std::vector<float> video_bounds = video_grid(frames, height, width);
        const std::vector<float> audio_bounds = audio_times(audio_tokens);
        transformer.begin_stage(StreamStage{video_bounds, stage.mask}, StreamStage{audio_bounds});
        const Buffer video_latent = upload(
            gpu, test::normal_f16(static_cast<std::size_t>(tokens * kSizes.latent), 0.0f, 1.0f, 97),
            "video latent");
        const Buffer audio_latent =
            upload(gpu,
                   test::normal_f16(static_cast<std::size_t>(audio_tokens * kSizes.latent), 0.0f,
                                    1.0f, 98),
                   "audio latent");
        const Buffer video_out =
            gpu.new_buffer(static_cast<std::size_t>(tokens * kSizes.latent) * 2,
                           runtime::Storage::shared, runtime::Residency::activations, "video out");
        const Buffer audio_out =
            gpu.new_buffer(static_cast<std::size_t>(audio_tokens * kSizes.latent) * 2,
                           runtime::Storage::shared, runtime::Residency::activations, "audio out");
        runtime::CommandBuffer commands = gpu.begin("transformer test: a forward built ahead");
        transformer.encode_step(
            commands,
            StreamStep{0.8f, runtime::view(video_context, DType::f16, {context, kSizes.video})},
            StreamStep{0.55f, runtime::view(audio_context, DType::f16, {context, kSizes.audio})});
        transformer.encode_patchify(
            commands, runtime::view(video_latent, DType::f16, {tokens, kSizes.latent}),
            runtime::view(audio_latent, DType::f16, {audio_tokens, kSizes.latent}));
        for (int block = 0; block < transformer.blocks(); ++block) {
            transformer.encode_block(commands, block);
        }
        transformer.encode_output(commands,
                                  runtime::Signal{DType::f16, tokens, kSizes.latent, 0,
                                                  video_out.gpu_address(), video_out.bytes()},
                                  runtime::Signal{DType::f16, audio_tokens, kSizes.latent, 0,
                                                  audio_out.gpu_address(), audio_out.bytes()});
        gpu.wait(gpu.commit(commands));
    }
    KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                   "a forward after pipeline_builds() builds no pipeline: " +
                       std::to_string(runtime::pipeline_builds() - built) + " built");
}

// Whether `encode` throws an error whose message holds `phrase`.
bool refused(const std::function<void()>& encode, const std::string& phrase) {
    try {
        encode();
    } catch (const Error& error) {
        return std::string(error.what()).find(phrase) != std::string::npos;
    }
    return false;
}

// Sparse video self-attention against dense, on the same weights and inputs, a 3 x 7 x 25 grid:
// 525 video tokens, 9 key blocks, the last of 13. At a tau that routes every key block, under each
// refinement, the block's additions meet the contract's measures against the dense block's: the
// centroid pass has no block left, nor the first-order term a block to correct. At tau 1 the
// routing leaves blocks out and the video's addition moves by more than ten times what rounding
// moved it there (3.8e-3 of its RMS against 1.5e-4 when written); listed among the dense layers,
// the block runs dense to the bit, as does a step without the sparse call after one with it. Steps
// that cannot run sparse are refused.
void check_sparse(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                  const TransformerWeights& weights, const Buffer& video_context,
                  const Buffer& audio_context, std::int64_t audio_tokens, std::int64_t context) {
    const TransformerShape shape{525, audio_tokens, context, context};
    Transformer dense(gpu, kernels, weights, shape);
    Transformer sparse(gpu, kernels, weights, shape,
                       TransformerOptions{.sparse_attention = true, .sparse_first_order = true});
    const auto run = [&](Transformer& transformer, const ltx2::SparseStep* step) {
        return run_block(gpu, transformer, video_context, audio_context, 3, 7, 25, audio_tokens,
                         context, true, step);
    };
    const BlockRun reference = run(dense, nullptr);
    double rounding = 0.0;  // the largest RMS the routed runs move the video's addition by
    for (const std::string_view name : {"off", "routing", "first-order", "all"}) {
        const ltx2::SparseStep every{.tau = -1e6,
                                     .refinement = *ltx2::SparseRefinement::parse(name)};
        const BlockRun routed = run(sparse, &every);
        const std::string label =
            "block 0, every key block routed, refinement " + std::string(name);
        KINOMTL_EXPECT(dispatches(routed.pipelines, "sparse_attention") > 0 &&
                           dispatches(routed.pipelines, "first_order") ==
                               (every.refinement.first_order ? 2 : 0) &&
                           dispatches(routed.pipelines, "error_scores") ==
                               (every.refinement.error_routing ? 1 : 0),
                       label + ": the sparse kernels its refinement runs");
        rounding = std::max(
            rounding, expect_contract(routed.video_added, reference.video_added, label + ", video")
                          .rms_ratio);
        expect_contract(routed.audio_added, reference.audio_added, label + ", audio");
    }

    const ltx2::SparseStep at_one{.tau = 1.0};
    const BlockRun fewer = run(sparse, &at_one);
    const test::ContractMeasures moved =
        contract_measures(fewer.video_added, reference.video_added);
    std::println("block 0 at tau 1 against dense: rms {:.2e} of the reference, cosine 1 - {:.2e}",
                 moved.rms_ratio, 1.0 - moved.cosine);
    KINOMTL_EXPECT(moved.finite && moved.rms_ratio > 10.0 * rounding && moved.cosine > 0.99,
                   "tau 1 leaves key blocks out, and the video's addition moves by more than "
                   "rounding: " +
                       std::to_string(moved.rms_ratio) + " against " + std::to_string(rounding));

    const std::int64_t first_block[] = {0};
    const ltx2::SparseStep listed{.tau = 1.0, .dense_layers = first_block};
    const BlockRun kept = run(sparse, &listed);
    const BlockRun after = run(sparse, nullptr);
    for (const BlockRun* dense_run : {&kept, &after}) {
        KINOMTL_EXPECT(dispatches(dense_run->pipelines, "sparse_attention") == 0 &&
                           same_bits(dense_run->video, reference.video) &&
                           same_bits(dense_run->audio, reference.audio),
                       dense_run == &kept
                           ? "a block among the dense layers runs dense, to the bit"
                           : "a step without the sparse call runs dense, to the bit");
    }

    // Steps that cannot run sparse.
    Transformer without_term(gpu, kernels, weights, shape,
                             TransformerOptions{.sparse_attention = true});
    const std::vector<float> video_bounds = video_grid(3, 7, 25);
    const std::vector<float> audio_bounds = audio_times(audio_tokens);
    const auto step = [&](Transformer& transformer, const ltx2::SparseStep* video_sparse,
                          const ltx2::SparseStep* audio_sparse) {
        transformer.begin_stage(StreamStage{video_bounds}, StreamStage{audio_bounds});
        StreamStep video{0.8f, runtime::view(video_context, DType::f16, {context, kSizes.video})};
        StreamStep audio{0.55f, runtime::view(audio_context, DType::f16, {context, kSizes.audio})};
        video.sparse = video_sparse;
        audio.sparse = audio_sparse;
        runtime::CommandBuffer commands = gpu.begin("transformer test: sparse refused");
        transformer.encode_step(commands, video, audio);
    };
    const auto order = [&](Transformer& transformer, const ltx2::VideoLatentShape& grid,
                           std::int64_t tokens, const ltx2::SparseRefinement& refinement) {
        runtime::CommandBuffer commands = gpu.begin("transformer test: sparse order");
        transformer.encode_sparse_order(commands, grid, tokens, refinement);
        gpu.wait(gpu.commit(commands));
    };
    const ltx2::SparseRefinement term{.error_routing = false, .first_order = true};
    const ltx2::SparseStep with_term{.tau = 1.0, .refinement = term};
    const ltx2::SparseStep nan_tau{.tau = std::numeric_limits<double>::quiet_NaN()};
    const std::int64_t past_last[] = {1};
    const ltx2::SparseStep outside{.tau = 1.0, .dense_layers = past_last};
    KINOMTL_EXPECT(refused([&] { step(dense, &at_one, nullptr); },
                           "the transformer was made without sparse attention") &&
                       refused([&] { order(dense, {3, 7, 25}, 525, {}); },
                               "the transformer was made without sparse attention"),
                   "a transformer made without sparse attention refuses a sparse step");
    KINOMTL_EXPECT(refused([&] { order(sparse, {3, 7, 26}, 546, {}); },
                           "a routing order of 546 tokens is outside the shape's 525"),
                   "an order past the shape's tokens is refused");
    KINOMTL_EXPECT(refused([&] { order(without_term, {3, 7, 25}, 525, term); },
                           "the first-order term needs a transformer made for it"),
                   "an order for the first-order term needs a transformer made for it");
    order(without_term, {3, 7, 25}, 525, {});
    KINOMTL_EXPECT(refused([&] { step(without_term, &with_term, nullptr); },
                           "the first-order term needs a transformer made for it"),
                   "a step with the first-order term needs a transformer made for it");
    order(sparse, {1, 7, 25}, 175, {});
    KINOMTL_EXPECT(refused([&] { step(sparse, &at_one, nullptr); },
                           "a sparse step needs its stage's routing order of the step's 525"),
                   "a step whose tokens the order does not cover is refused");
    order(sparse, {3, 7, 25}, 525, {});
    KINOMTL_EXPECT(
        refused([&] { step(sparse, nullptr, &at_one); }, "sparse attention is the video's only") &&
            refused([&] { step(sparse, &nan_tau, nullptr); }, "tau must be finite") &&
            refused([&] { step(sparse, &outside, nullptr); },
                    "dense layer 1 is outside blocks 0 to 0"),
        "audio sparse attention, a tau not finite and a dense layer past the last "
        "block are refused");
}

// Both streams' rows for block `b`: the video's for each of `video_timesteps` (times the
// timestep multiplier), each token's timestep `video_token`; the prompt's from sigma's, and each
// A/V gate from the other stream's sigma.
void set_rows(const Reference& ref, const std::string& b, StreamReference& v, StreamReference& a,
              const std::vector<double>& video_timesteps, const std::vector<int>& video_token,
              double video_t, double audio_t) {
    v.rows = {{}, video_token};
    v.av = {{}, video_token};
    const Values video_gate = ref.rows(b + "scale_shift_table_a2v_ca_video", 4, 1,
                                       "av_ca_a2v_gate_adaln_single", audio_t, v.width);
    for (const double t : video_timesteps) {
        v.rows.sets.push_back(ref.rows(b + "scale_shift_table", 0, 9, "adaln_single", t, v.width));
        // The A/V rows: four from the stream's own timestep, the gate from the other stream's.
        Values av = ref.rows(b + "scale_shift_table_a2v_ca_video", 0, 4,
                             "av_ca_video_scale_shift_adaln_single", t, v.width);
        av.insert(av.end(), video_gate.begin(), video_gate.end());
        v.av.sets.push_back(std::move(av));
    }
    v.prompt = {
        {ref.rows(b + "prompt_scale_shift_table", 0, 2, "prompt_adaln_single", video_t, v.width)},
        {}};
    a.rows = {
        {ref.rows(b + "audio_scale_shift_table", 0, 9, "audio_adaln_single", audio_t, a.width)},
        {}};
    a.prompt = {{ref.rows(b + "audio_prompt_scale_shift_table", 0, 2, "audio_prompt_adaln_single",
                          audio_t, a.width)},
                {}};
    Values audio_av = ref.rows(b + "scale_shift_table_a2v_ca_audio", 0, 4,
                               "av_ca_audio_scale_shift_adaln_single", audio_t, a.width);
    const Values audio_gate = ref.rows(b + "scale_shift_table_a2v_ca_audio", 4, 1,
                                       "av_ca_v2a_gate_adaln_single", video_t, a.width);
    audio_av.insert(audio_av.end(), audio_gate.begin(), audio_gate.end());
    a.av = {{audio_av}, {}};
}

// The reference block over both streams, with `coherence` on the video's self-attention.
void run_reference(const Reference& ref, const std::string& b, StreamReference& v,
                   StreamReference& a, RefCoherence* coherence = nullptr) {
    self_and_text(ref, v, b, coherence);
    self_and_text(ref, a, b);
    av(ref, v, a, b);
    feed_forward(ref, v, b);
    feed_forward(ref, a, b);
}

// Video bounds [3, tokens, 2] with `appended` tokens after a frames x height x width grid's: a
// conditioning frame's height x width tokens at pixel frame `frame`, one frame long.
std::vector<float> with_appended(std::int64_t frames, std::int64_t height, std::int64_t width,
                                 std::int64_t frame) {
    const std::vector<float> grid = video_grid(frames, height, width);
    const std::vector<float> keyframe = video_grid(1, height, width);
    const std::int64_t base = frames * height * width, extra = height * width;
    std::vector<float> bounds;
    for (int axis = 0; axis < 3; ++axis) {
        bounds.insert(bounds.end(), grid.begin() + axis * base * 2,
                      grid.begin() + (axis + 1) * base * 2);
        for (std::int64_t t = 0; t < extra; ++t) {
            if (axis == 0) {
                bounds.push_back(static_cast<float>(frame) / 25.0f);
                bounds.push_back(static_cast<float>(frame + 1) / 25.0f);
            } else {
                const auto at = static_cast<std::size_t>((axis * extra + t) * 2);
                bounds.push_back(keyframe[at]);
                bounds.push_back(keyframe[at + 1]);
            }
        }
    }
    return bounds;
}

// What block 0 adds to the video and leaves in the audio for a step with `mask`.
struct MaskedRun {
    std::vector<float> video;
    std::vector<float> audio;
    std::vector<std::string> pipelines;
};

MaskedRun run_masked(runtime::Gpu& gpu, Transformer& transformer, const Buffer& video_context,
                     const Buffer& audio_context, std::int64_t context,
                     const std::vector<float>& video_bounds, std::span<const float> mask,
                     const std::vector<_Float16>& video_x, const std::vector<_Float16>& audio_x,
                     float video_sigma, float audio_sigma) {
    const std::vector<float> audio_bounds =
        audio_times(static_cast<std::int64_t>(audio_x.size()) / kSizes.audio);
    transformer.begin_stage(StreamStage{video_bounds, mask}, StreamStage{audio_bounds});
    runtime::CommandBuffer step = gpu.begin("transformer test: masked step");
    transformer.encode_step(
        step,
        StreamStep{video_sigma, runtime::view(video_context, DType::f16, {context, kSizes.video})},
        StreamStep{audio_sigma, runtime::view(audio_context, DType::f16, {context, kSizes.audio})});
    gpu.wait(gpu.commit(step));
    write_hidden(transformer.video(), video_x);
    write_hidden(transformer.audio(), audio_x);
    gpu.set_dispatch_timing(true);
    runtime::CommandBuffer block = gpu.begin("transformer test: masked block 0");
    transformer.encode_block(block, 0);
    gpu.wait(gpu.commit(block));
    MaskedRun run;
    for (const runtime::DispatchTiming& timing : gpu.take_dispatch_timings()) {
        run.pipelines.push_back(timing.pipeline);
    }
    gpu.set_dispatch_timing(false);
    run.video = read_hidden(transformer.video(), video_x.size());
    run.audio = read_hidden(transformer.audio(), audio_x.size());
    return run;
}

// A conditioned step: a 2 x 4 x 5 grid whose first frame holds an anchor at strength 0.75 (mask
// 0.25), then a keyframe's 4 x 5 tokens at strength 1 (mask 0), appended at pixel frame 5. Each
// token's timestep is its mask times sigma, three distinct ones; block 0 over F32 hidden states
// meets the contract against the reference with each token's own rows, the prompt's and the A/V
// gates still from the streams' sigmas. A mask of ones gives the bits of no mask. And on a
// 4 x 7 x 25 grid whose first frame (175 tokens) is masked 0.5, the 525 generated tokens after it
// run the rank-26 feed-forward while the first frame's run takes the dense one, within the
// contract of the dense block with the same mask.
void check_conditioned(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                       const TransformerWeights& weights, const test::Checkpoint& checkpoint,
                       const Buffer& video_context_buffer, const Buffer& audio_context_buffer,
                       const std::vector<_Float16>& video_context,
                       const std::vector<_Float16>& audio_context) {
    constexpr std::int64_t kBase = 40, kTokens = 60, kAudioTokens = 12, kContext = 9;
    const float video_sigma = 0.8f, audio_sigma = 0.55f;
    std::vector<float> mask(kTokens, 1.0f);
    std::fill(mask.begin(), mask.begin() + 20, 0.25f);
    std::fill(mask.begin() + kBase, mask.end(), 0.0f);
    const std::vector<float> bounds = with_appended(2, 4, 5, 5);
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(kTokens * kSizes.video), 0.0f, 1.0f, 91);
    const std::vector<_Float16> audio_x =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), 0.0f, 1.0f, 92);
    Transformer transformer(gpu, kernels, weights,
                            TransformerShape{kTokens, kAudioTokens, kContext, kContext, 3});
    const MaskedRun run =
        run_masked(gpu, transformer, video_context_buffer, audio_context_buffer, kContext, bounds,
                   mask, video_x, audio_x, video_sigma, audio_sigma);

    const Reference ref{checkpoint};
    const std::string b = test::kLtxPrefix + "transformer_blocks.0.";
    const TransformerConfig config = weights.config();
    StreamReference v{"",
                      "ff.",
                      kSizes.video,
                      kSizes.video_heads,
                      kSizes.video / kSizes.video_heads,
                      kTokens,
                      kContext,
                      doubles(video_x),
                      doubles(video_context),
                      scaled(bounds, 3, config.video_max_pos),
                      3,
                      {},
                      {},
                      {}};
    StreamReference a{"audio_",
                      "audio_ff.",
                      kSizes.audio,
                      kSizes.audio_heads,
                      kSizes.audio / kSizes.audio_heads,
                      kAudioTokens,
                      kContext,
                      doubles(audio_x),
                      doubles(audio_context),
                      scaled(audio_times(kAudioTokens), 1, std::array{config.audio_max_pos}),
                      1,
                      {},
                      {},
                      {}};
    // The distinct masks in order of first appearance: 0.25, 1, 0.
    std::vector<double> timesteps;
    for (const float m : {0.25f, 1.0f, 0.0f}) {
        const float t = m * video_sigma;
        timesteps.push_back(static_cast<double>(t * 1000.0f));
    }
    std::vector<int> token(kTokens, 1);
    std::fill(token.begin(), token.begin() + 20, 0);
    std::fill(token.begin() + kBase, token.end(), 2);
    set_rows(ref, b, v, a, timesteps, token, static_cast<double>(video_sigma * 1000.0f),
             static_cast<double>(audio_sigma * 1000.0f));
    run_reference(ref, b, v, a);
    for (const bool video : {true, false}) {
        const std::vector<_Float16>& in = video ? video_x : audio_x;
        const std::vector<float>& out = video ? run.video : run.audio;
        const StreamReference& s = video ? v : a;
        Values added(in.size()), exact(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            added[i] = static_cast<double>(out[i]) - static_cast<double>(in[i]);
            exact[i] = s.x[i] - static_cast<double>(in[i]);
        }
        expect_contract(
            added, exact,
            std::string("block 0 with three video timesteps, ") + (video ? "video" : "audio"));
    }

    const std::vector<float> ones(kTokens, 1.0f);
    const MaskedRun uniform =
        run_masked(gpu, transformer, video_context_buffer, audio_context_buffer, kContext, bounds,
                   ones, video_x, audio_x, video_sigma, audio_sigma);
    const MaskedRun unmasked =
        run_masked(gpu, transformer, video_context_buffer, audio_context_buffer, kContext, bounds,
                   {}, video_x, audio_x, video_sigma, audio_sigma);
    KINOMTL_EXPECT(
        same_bits(uniform.video, unmasked.video) && same_bits(uniform.audio, unmasked.audio),
        "a mask of ones gives the bits of no mask");

    // Above the rank-26 floor.
    constexpr std::int64_t kWide = 700;
    std::vector<float> wide_mask(kWide, 1.0f);
    std::fill(wide_mask.begin(), wide_mask.begin() + 175, 0.5f);
    const std::vector<float> wide_bounds = video_grid(4, 7, 25);
    const std::vector<_Float16> wide_x =
        test::normal_f16(static_cast<std::size_t>(kWide * kSizes.video), 0.0f, 1.0f, 93);
    const TransformerShape shape{kWide, kAudioTokens, kContext, kContext, 2};
    Transformer on(gpu, kernels, weights, shape);
    Transformer off(gpu, kernels, weights, shape, TransformerOptions{.rank26_feed_forward = false});
    const MaskedRun fast =
        run_masked(gpu, on, video_context_buffer, audio_context_buffer, kContext, wide_bounds,
                   wide_mask, wide_x, audio_x, video_sigma, audio_sigma);
    const MaskedRun dense =
        run_masked(gpu, off, video_context_buffer, audio_context_buffer, kContext, wide_bounds,
                   wide_mask, wide_x, audio_x, video_sigma, audio_sigma);
    const auto ran = [](const MaskedRun& r, const char* name) {
        return std::any_of(r.pipelines.begin(), r.pipelines.end(),
                           [&](const std::string& p) { return p.find(name) != std::string::npos; });
    };
    KINOMTL_EXPECT(ran(fast, "kinomtl_rank26_") && !ran(dense, "kinomtl_rank26_"),
                   "the 525-token run takes the rank-26 kernels with rank-26 on");
    Values fast_added(wide_x.size()), dense_added(wide_x.size());
    for (std::size_t i = 0; i < wide_x.size(); ++i) {
        fast_added[i] = static_cast<double>(fast.video[i]) - static_cast<double>(wide_x[i]);
        dense_added[i] = static_cast<double>(dense.video[i]) - static_cast<double>(wide_x[i]);
    }
    expect_contract(fast_added, dense_added,
                    "block 0 with a masked first frame, rank-26 against dense, video");
}

// The rank-26 attention projections on against off, the feed-forward dense on both sides to see
// the projections alone, on the same weights and inputs. A 4 x 32 x 32 grid, 4,096 video tokens:
// every video-token projection reaches its floor (Rank26Projections::layout()), so all ten take
// the rank-26 projection kernels in two chunks of 2,048 rows, layout 102 for self and text
// attention's six square ones and a2v's widening output, 120 for a2v's queries and v2a's keys and
// values (a weight-forms dispatch a layer, a combine dispatch a layer's chunk, and a left-forms
// dispatch a call's chunk, self-attention's queries, keys and values one call and v2a's keys and
// values another: 10 + 20 + 14), and both streams' additions meet the contract's measures against
// the dense block's (the audio reads the video's keys and values in v2a). 511 tokens, below every
// floor: the dense block to the bit. And a conditioned step of 700 tokens whose first frame, 175
// tokens, is masked 0.5: the queries, keys and values of all 700 rows and the outputs of the
// 525-token run take rank-26, nine calls in layout 012, while the first frame's run takes the dense
// outputs, within the contract of the dense block with the same mask.
void check_rank26_projections(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                              const TransformerWeights& weights, const Buffer& video_context,
                              const Buffer& audio_context, std::int64_t audio_tokens,
                              std::int64_t context) {
    const TransformerOptions with{.rank26_feed_forward = false, .rank26_projections = true};
    const TransformerOptions without{.rank26_feed_forward = false};
    {
        const TransformerShape shape{4096, audio_tokens, context, context};
        Transformer on(gpu, kernels, weights, shape, with);
        Transformer off(gpu, kernels, weights, shape, without);
        KINOMTL_EXPECT(on.rank26_projections() && !off.rank26_projections(),
                       "rank-26 projections are set up when asked for, and only then");
        const BlockRun fast = run_block(gpu, on, video_context, audio_context, 4, 32, 32,
                                        audio_tokens, context, true);
        const BlockRun dense = run_block(gpu, off, video_context, audio_context, 4, 32, 32,
                                         audio_tokens, context, true);
        const std::int64_t square = dispatches(fast.pipelines, "kinomtl_r26p_weight_forms_102");
        const std::int64_t narrowing = dispatches(fast.pipelines, "kinomtl_r26p_weight_forms_120");
        KINOMTL_EXPECT(square == 7 && narrowing == 3 &&
                           dispatches(fast.pipelines, "kinomtl_r26p_") == 10 + 20 + 14 &&
                           dispatches(dense.pipelines, "kinomtl_r26p_") == 0,
                       "4,096 tokens take all ten video projections through rank-26, 102 seven "
                       "times and 120 three, in two chunks of 2,048 rows each (" +
                           std::to_string(square) + ", " + std::to_string(narrowing) + ")");
        expect_contract(fast.video_added, dense.video_added,
                        "block 0 at 4,096 tokens, rank-26 projections against dense, video");
        expect_contract(fast.audio_added, dense.audio_added,
                        "block 0 at 4,096 tokens, rank-26 projections against dense, audio");
    }
    {
        const TransformerShape shape{511, audio_tokens, context, context};
        Transformer on(gpu, kernels, weights, shape, with);
        Transformer off(gpu, kernels, weights, shape, without);
        const BlockRun below =
            run_block(gpu, on, video_context, audio_context, 1, 7, 73, audio_tokens, context, true);
        const BlockRun dense = run_block(gpu, off, video_context, audio_context, 1, 7, 73,
                                         audio_tokens, context, false);
        KINOMTL_EXPECT(
            !on.rank26_projections() && dispatches(below.pipelines, "kinomtl_r26p_") == 0 &&
                same_bits(below.video, dense.video) && same_bits(below.audio, dense.audio),
            "511 tokens set up no projections and run the dense block, to the bit");
    }
    constexpr std::int64_t kWide = 700;
    const float video_sigma = 0.8f, audio_sigma = 0.55f;
    std::vector<float> mask(kWide, 1.0f);
    std::fill(mask.begin(), mask.begin() + 175, 0.5f);
    const std::vector<float> bounds = video_grid(4, 7, 25);
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(kWide * kSizes.video), 0.0f, 1.0f, 95);
    const std::vector<_Float16> audio_x =
        test::normal_f16(static_cast<std::size_t>(audio_tokens * kSizes.audio), 0.0f, 1.0f, 96);
    const TransformerShape shape{kWide, audio_tokens, context, context, 2};
    Transformer on(gpu, kernels, weights, shape, with);
    Transformer off(gpu, kernels, weights, shape, without);
    const MaskedRun fast = run_masked(gpu, on, video_context, audio_context, context, bounds, mask,
                                      video_x, audio_x, video_sigma, audio_sigma);
    const MaskedRun dense = run_masked(gpu, off, video_context, audio_context, context, bounds,
                                       mask, video_x, audio_x, video_sigma, audio_sigma);
    const std::int64_t calls = dispatches(fast.pipelines, "kinomtl_r26p_weight_forms_012");
    KINOMTL_EXPECT(calls == 9 && dispatches(fast.pipelines, "kinomtl_r26p_weight_forms_") == 9,
                   "the conditioned step takes nine projections through rank-26 in layout 012, "
                   "the 175-token run's outputs dense (" +
                       std::to_string(calls) + ")");
    for (const bool video : {true, false}) {
        const std::vector<_Float16>& in = video ? video_x : audio_x;
        const std::vector<float>& a = video ? fast.video : fast.audio;
        const std::vector<float>& b = video ? dense.video : dense.audio;
        Values fast_added(in.size()), dense_added(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            fast_added[i] = static_cast<double>(a[i]) - static_cast<double>(in[i]);
            dense_added[i] = static_cast<double>(b[i]) - static_cast<double>(in[i]);
        }
        expect_contract(fast_added, dense_added,
                        std::string("block 0 with a masked first frame, rank-26 projections "
                                    "against dense, ") +
                            (video ? "video" : "audio"));
    }
}

// The video output head of a conditioned step, without blocks: each token's hidden state
// layer-normalized, modulated by the output table plus its own timestep's embedded row, and
// projected, against the same in double, within the contract.
void check_output_conditioned(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                              const TransformerWeights& weights, const test::Checkpoint& checkpoint,
                              const Buffer& video_context_buffer,
                              const Buffer& audio_context_buffer) {
    constexpr std::int64_t kTokens = 60, kAudioTokens = 12, kContext = 9;
    const float video_sigma = 0.8f;
    std::vector<float> mask(kTokens, 1.0f);
    std::fill(mask.begin(), mask.begin() + 20, 0.25f);
    std::fill(mask.begin() + 40, mask.end(), 0.0f);
    const std::vector<float> bounds = with_appended(2, 4, 5, 5);
    Transformer transformer(gpu, kernels, weights,
                            TransformerShape{kTokens, kAudioTokens, kContext, kContext, 3});
    transformer.begin_stage(StreamStage{bounds, mask}, StreamStage{audio_times(kAudioTokens)});
    runtime::CommandBuffer step = gpu.begin("transformer test: masked output step");
    transformer.encode_step(step,
                            StreamStep{video_sigma, runtime::view(video_context_buffer, DType::f16,
                                                                  {kContext, kSizes.video})},
                            StreamStep{0.55f, runtime::view(audio_context_buffer, DType::f16,
                                                            {kContext, kSizes.audio})});
    gpu.wait(gpu.commit(step));
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(kTokens * kSizes.video), 0.5f, 1.0f, 95);
    write_hidden(transformer.video(), video_x);
    write_hidden(
        transformer.audio(),
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), 0.0f, 1.0f, 96));
    const Buffer video_out =
        gpu.new_buffer(static_cast<std::size_t>(kTokens * kSizes.latent) * 2,
                       runtime::Storage::shared, runtime::Residency::activations, "video out");
    const Buffer audio_out =
        gpu.new_buffer(static_cast<std::size_t>(kAudioTokens * kSizes.latent) * 2,
                       runtime::Storage::shared, runtime::Residency::activations, "audio out");
    runtime::CommandBuffer output = gpu.begin("transformer test: masked output heads");
    transformer.encode_output(output,
                              runtime::Signal{DType::f16, kTokens, kSizes.latent, 0,
                                              video_out.gpu_address(), video_out.bytes()},
                              runtime::Signal{DType::f16, kAudioTokens, kSizes.latent, 0,
                                              audio_out.gpu_address(), audio_out.bytes()});
    gpu.wait(gpu.commit(output));

    const Reference ref{checkpoint};
    const Values& table = ref.values(test::kLtxPrefix + "scale_shift_table");
    std::vector<Values> embedded;
    for (const float m : {0.25f, 1.0f, 0.0f}) {
        const float t = m * video_sigma;
        embedded.push_back(ref.embedded("adaln_single", static_cast<double>(t * 1000.0f)));
    }
    const std::int64_t width = kSizes.video;
    Values modulated(static_cast<std::size_t>(kTokens * width));
    for (std::int64_t t = 0; t < kTokens; ++t) {
        const Values& e = embedded[static_cast<std::size_t>(t < 20 ? 0 : t < 40 ? 1 : 2)];
        double mean = 0.0, squares = 0.0;
        for (std::int64_t n = 0; n < width; ++n) {
            mean += static_cast<double>(video_x[static_cast<std::size_t>(t * width + n)]);
        }
        mean /= static_cast<double>(width);
        for (std::int64_t n = 0; n < width; ++n) {
            const double d =
                static_cast<double>(video_x[static_cast<std::size_t>(t * width + n)]) - mean;
            squares += d * d;
        }
        const double inverse = 1.0 / std::sqrt(squares / static_cast<double>(width) + kEps);
        for (std::int64_t n = 0; n < width; ++n) {
            const auto i = static_cast<std::size_t>(t * width + n);
            const double shift =
                table[static_cast<std::size_t>(n)] + e[static_cast<std::size_t>(n)];
            const double scale =
                table[static_cast<std::size_t>(width + n)] + e[static_cast<std::size_t>(n)];
            modulated[i] =
                (static_cast<double>(video_x[i]) - mean) * inverse * (1.0 + scale) + shift;
        }
    }
    const Values exact = ref.linear(modulated, kTokens, test::kLtxPrefix + "proj_out");
    const auto out = video_out.bytes().values<_Float16>();
    expect_contract(Values(out.begin(), out.begin() + exact.size()), exact,
                    "the video output head with three timesteps");
}

// Block 0's outputs over FP16 hidden states, video then audio, then over F32 ones.
// A transformer made without audio tokens runs the video alone, as LTX's forward without audio:
// block 0's video addition meets the contract against the reference block's video run alone
// (self-attention, text attention, feed-forward), and falls outside it against the full block's,
// whose a2v attention adds to the video, so the check sees which ran. Over weights without the
// audio branch (AudioWeights::skip) it gives the same bits, and such weights refuse a transformer
// with audio tokens. Audio for it is refused: a stage's positions, a step's context and its hidden
// states; so is a shape that gives the audio tokens without context rows.
void check_video_only(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const runtime::SafetensorsFile& file, const TransformerWeights& weights,
                      const test::Checkpoint& checkpoint, const Buffer& video_context_buffer,
                      const Buffer& audio_context_buffer,
                      const std::vector<_Float16>& video_context,
                      const std::vector<_Float16>& audio_context) {
    constexpr std::int64_t kVideoTokens = 40, kAudioTokens = 12, kContext = 9;
    const float video_sigma = 0.8f, audio_sigma = 0.55f;
    const std::vector<float> video_bounds = video_grid(2, 4, 5);
    const std::vector<float> audio_bounds = audio_times(kAudioTokens);
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(kVideoTokens * kSizes.video), 0.0f, 1.0f, 96);
    const std::vector<_Float16> audio_x =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), 0.0f, 1.0f, 97);
    const runtime::TensorView video_context_view =
        runtime::view(video_context_buffer, DType::f16, {kContext, kSizes.video});
    const runtime::TensorView audio_context_view =
        runtime::view(audio_context_buffer, DType::f16, {kContext, kSizes.audio});

    // Block 0 of the video alone from `video_x`: what it leaves in the video's hidden state.
    const auto run_alone = [&](Transformer& transformer) {
        transformer.begin_stage(StreamStage{video_bounds});
        runtime::CommandBuffer step = gpu.begin("transformer test: video alone, step");
        transformer.encode_step(step, StreamStep{video_sigma, video_context_view});
        gpu.wait(gpu.commit(step));
        write_hidden(transformer.video(), video_x);
        runtime::CommandBuffer block = gpu.begin("transformer test: video alone, block 0");
        transformer.encode_block(block, 0);
        gpu.wait(gpu.commit(block));
        return read_hidden(transformer.video(), video_x.size());
    };
    Transformer alone(gpu, kernels, weights, TransformerShape{kVideoTokens, 0, kContext, 0});
    KINOMTL_EXPECT(!alone.has_audio(),
                   "a transformer made without audio tokens has no audio stream");
    const std::vector<float> out = run_alone(alone);

    // Over weights without the audio branch, which the video alone never reads.
    const TransformerWeights video_weights(gpu, kernels, file, weights.config(), nullptr,
                                           ltx2::BlockBind::now, {}, ltx2::AudioWeights::skip);
    Transformer lean(gpu, kernels, video_weights, TransformerShape{kVideoTokens, 0, kContext, 0});
    KINOMTL_EXPECT(same_bits(run_alone(lean), out),
                   "the video alone gives the same bits over weights without the audio branch");
    test::expect_refused(
        [&] {
            const Transformer both(
                gpu, kernels, video_weights,
                TransformerShape{kVideoTokens, kAudioTokens, kContext, kContext});
        },
        "audio tokens over weights without the audio branch",
        "needs weights that hold the audio branch");

    const Reference ref{checkpoint};
    const std::string b = test::kLtxPrefix + "transformer_blocks.0.";
    const TransformerConfig config = weights.config();
    const double video_t = static_cast<double>(video_sigma * 1000.0f);
    const double audio_t = static_cast<double>(audio_sigma * 1000.0f);
    StreamReference v{"",
                      "ff.",
                      kSizes.video,
                      kSizes.video_heads,
                      kSizes.video / kSizes.video_heads,
                      kVideoTokens,
                      kContext,
                      doubles(video_x),
                      doubles(video_context),
                      scaled(video_bounds, 3, config.video_max_pos),
                      3,
                      {},
                      {},
                      {}};
    StreamReference a{"audio_",
                      "audio_ff.",
                      kSizes.audio,
                      kSizes.audio_heads,
                      kSizes.audio / kSizes.audio_heads,
                      kAudioTokens,
                      kContext,
                      doubles(audio_x),
                      doubles(audio_context),
                      scaled(audio_bounds, 1, std::array{config.audio_max_pos}),
                      1,
                      {},
                      {},
                      {}};
    set_rows(ref, b, v, a, {video_t}, {}, video_t, audio_t);
    StreamReference video_alone = v;
    self_and_text(ref, video_alone, b);
    feed_forward(ref, video_alone, b);
    run_reference(ref, b, v, a);
    Values added(video_x.size()), exact_alone(video_x.size()), exact_full(video_x.size());
    for (std::size_t i = 0; i < video_x.size(); ++i) {
        const auto in = static_cast<double>(video_x[i]);
        added[i] = static_cast<double>(out[i]) - in;
        exact_alone[i] = video_alone.x[i] - in;
        exact_full[i] = v.x[i] - in;
    }
    expect_contract(added, exact_alone, "block 0 without audio, video");
    const test::ContractMeasures full = contract_measures(added, exact_full);
    KINOMTL_EXPECT(full.max_ratio > 0x1p-8 && full.rms_ratio > 0x1p-8,
                   "against the full block, whose a2v attention adds to the video, the video "
                   "alone falls outside the bounds: max " +
                       std::to_string(full.max_ratio) + ", rms " + std::to_string(full.rms_ratio));

    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("transformer test: audio context");
            alone.encode_step(commands, StreamStep{video_sigma, video_context_view},
                              StreamStep{audio_sigma, audio_context_view});
        },
        "an audio context for a transformer without audio",
        "made without audio tokens, so its steps take no audio context");
    test::expect_refused([&] { static_cast<void>(alone.audio()); },
                         "the audio hidden states of a transformer without audio",
                         "made without audio tokens");
    test::expect_refused(
        [&] { alone.begin_stage(StreamStage{video_bounds}, StreamStage{audio_bounds}); },
        "a stage with audio for a transformer without audio",
        "made without audio tokens, so its stages have no audio");
    test::expect_refused(
        [&] {
            const Transformer silent(gpu, kernels, weights,
                                     TransformerShape{kVideoTokens, kAudioTokens, kContext, 0});
        },
        "audio tokens without context rows",
        "the shape gives the audio both tokens and context rows, or neither");
}

// A transformer made without video tokens runs the audio alone, as LTX's audio-only model does for
// text to audio: block 0's audio addition meets the contract against the reference block's audio
// run alone (self-attention, text attention, feed-forward), and falls outside it against the full
// block's, whose v2a attention adds to the audio, so the check sees which ran. Over weights without
// the video branch (VideoWeights::skip) it gives the same bits, and such weights refuse a
// transformer with video tokens. Its output head gives, from the same hidden states and sigma, the
// bits of the joint transformer's audio head. Video for it is refused: a stage's positions, a
// step's context, a latent to patchify and its hidden states; so is a shape that gives the video
// tokens without context rows, or no tokens at all.
void check_audio_only(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const runtime::SafetensorsFile& file, const TransformerWeights& weights,
                      const test::Checkpoint& checkpoint, const Buffer& video_context_buffer,
                      const Buffer& audio_context_buffer,
                      const std::vector<_Float16>& video_context,
                      const std::vector<_Float16>& audio_context) {
    constexpr std::int64_t kVideoTokens = 40, kAudioTokens = 12, kContext = 9;
    const float video_sigma = 0.8f, audio_sigma = 0.55f;
    const std::vector<float> video_bounds = video_grid(2, 4, 5);
    const std::vector<float> audio_bounds = audio_times(kAudioTokens);
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(kVideoTokens * kSizes.video), 0.0f, 1.0f, 98);
    const std::vector<_Float16> audio_x =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), 0.0f, 1.0f, 99);
    const runtime::TensorView video_context_view =
        runtime::view(video_context_buffer, DType::f16, {kContext, kSizes.video});
    const runtime::TensorView audio_context_view =
        runtime::view(audio_context_buffer, DType::f16, {kContext, kSizes.audio});

    // Block 0 of the audio alone from `audio_x`: what it leaves in the audio's hidden state.
    const auto run_alone = [&](Transformer& transformer) {
        transformer.begin_stage(StreamStage{}, StreamStage{audio_bounds});
        runtime::CommandBuffer step = gpu.begin("transformer test: audio alone, step");
        transformer.encode_step(step, StreamStep{}, StreamStep{audio_sigma, audio_context_view});
        gpu.wait(gpu.commit(step));
        write_hidden(transformer.audio(), audio_x);
        runtime::CommandBuffer block = gpu.begin("transformer test: audio alone, block 0");
        transformer.encode_block(block, 0);
        gpu.wait(gpu.commit(block));
        return read_hidden(transformer.audio(), audio_x.size());
    };
    Transformer alone(gpu, kernels, weights, TransformerShape{0, kAudioTokens, 0, kContext});
    KINOMTL_EXPECT(!alone.has_video() && alone.has_audio(),
                   "a transformer made without video tokens has no video stream");
    const std::vector<float> out = run_alone(alone);

    // Over weights without the video branch, which the audio alone never reads.
    const TransformerWeights audio_weights(gpu, kernels, file, weights.config(), nullptr,
                                           ltx2::BlockBind::now, {}, ltx2::AudioWeights::bind,
                                           ltx2::VideoWeights::skip);
    Transformer lean(gpu, kernels, audio_weights, TransformerShape{0, kAudioTokens, 0, kContext});
    KINOMTL_EXPECT(same_bits(run_alone(lean), out),
                   "the audio alone gives the same bits over weights without the video branch");
    test::expect_refused(
        [&] {
            const Transformer both(
                gpu, kernels, audio_weights,
                TransformerShape{kVideoTokens, kAudioTokens, kContext, kContext});
        },
        "video tokens over weights without the video branch",
        "needs weights that hold the video branch");

    const Reference ref{checkpoint};
    const std::string b = test::kLtxPrefix + "transformer_blocks.0.";
    const TransformerConfig config = weights.config();
    const double video_t = static_cast<double>(video_sigma * 1000.0f);
    const double audio_t = static_cast<double>(audio_sigma * 1000.0f);
    StreamReference v{"",
                      "ff.",
                      kSizes.video,
                      kSizes.video_heads,
                      kSizes.video / kSizes.video_heads,
                      kVideoTokens,
                      kContext,
                      doubles(video_x),
                      doubles(video_context),
                      scaled(video_bounds, 3, config.video_max_pos),
                      3,
                      {},
                      {},
                      {}};
    StreamReference a{"audio_",
                      "audio_ff.",
                      kSizes.audio,
                      kSizes.audio_heads,
                      kSizes.audio / kSizes.audio_heads,
                      kAudioTokens,
                      kContext,
                      doubles(audio_x),
                      doubles(audio_context),
                      scaled(audio_bounds, 1, std::array{config.audio_max_pos}),
                      1,
                      {},
                      {},
                      {}};
    set_rows(ref, b, v, a, {video_t}, {}, video_t, audio_t);
    StreamReference audio_alone = a;
    self_and_text(ref, audio_alone, b);
    feed_forward(ref, audio_alone, b);
    run_reference(ref, b, v, a);
    Values added(audio_x.size()), exact_alone(audio_x.size()), exact_full(audio_x.size());
    for (std::size_t i = 0; i < audio_x.size(); ++i) {
        const auto in = static_cast<double>(audio_x[i]);
        added[i] = static_cast<double>(out[i]) - in;
        exact_alone[i] = audio_alone.x[i] - in;
        exact_full[i] = a.x[i] - in;
    }
    expect_contract(added, exact_alone, "block 0 without video, audio");
    const test::ContractMeasures full = contract_measures(added, exact_full);
    KINOMTL_EXPECT(full.max_ratio > 0x1p-8 && full.rms_ratio > 0x1p-8,
                   "against the full block, whose v2a attention adds to the audio, the audio "
                   "alone falls outside the bounds: max " +
                       std::to_string(full.max_ratio) + ", rms " + std::to_string(full.rms_ratio));

    // The output head: the same hidden states and sigma through the audio alone's and the joint
    // transformer's audio heads.
    const auto audio_head = [&](Transformer& transformer, bool joint) {
        if (joint) {
            transformer.begin_stage(StreamStage{video_bounds}, StreamStage{audio_bounds});
        } else {
            transformer.begin_stage(StreamStage{}, StreamStage{audio_bounds});
        }
        runtime::CommandBuffer commands = gpu.begin("transformer test: audio output head");
        transformer.encode_step(commands,
                                joint ? StreamStep{video_sigma, video_context_view} : StreamStep{},
                                StreamStep{audio_sigma, audio_context_view});
        gpu.wait(gpu.commit(commands));
        if (joint) {
            write_hidden(transformer.video(), video_x);
        }
        write_hidden(transformer.audio(), audio_x);
        const Buffer video_out =
            gpu.new_buffer(static_cast<std::size_t>(kVideoTokens * kSizes.latent) * 2,
                           runtime::Storage::shared, runtime::Residency::activations, "video out");
        const Buffer audio_out =
            gpu.new_buffer(static_cast<std::size_t>(kAudioTokens * kSizes.latent) * 2,
                           runtime::Storage::shared, runtime::Residency::activations, "audio out");
        runtime::CommandBuffer head = gpu.begin("transformer test: audio output head, heads");
        transformer.encode_output(head,
                                  joint
                                      ? runtime::Signal{DType::f16, kVideoTokens, kSizes.latent, 0,
                                                        video_out.gpu_address(), video_out.bytes()}
                                      : runtime::Signal{},
                                  runtime::Signal{DType::f16, kAudioTokens, kSizes.latent, 0,
                                                  audio_out.gpu_address(), audio_out.bytes()});
        gpu.wait(gpu.commit(head));
        const auto values = audio_out.bytes().values<std::uint16_t>();
        return std::vector<std::uint16_t>(values.begin(),
                                          values.begin() + kAudioTokens * kSizes.latent);
    };
    Transformer joint(gpu, kernels, weights,
                      TransformerShape{kVideoTokens, kAudioTokens, kContext, kContext});
    KINOMTL_EXPECT(audio_head(lean, false) == audio_head(joint, true),
                   "the audio alone's output head gives the bits of the joint transformer's "
                   "audio head");

    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("transformer test: video context");
            alone.encode_step(commands, StreamStep{video_sigma, video_context_view},
                              StreamStep{audio_sigma, audio_context_view});
        },
        "a video context for a transformer without video",
        "made without video tokens, so its steps take no video context");
    test::expect_refused([&] { static_cast<void>(alone.video()); },
                         "the video hidden states of a transformer without video",
                         "made without video tokens");
    test::expect_refused(
        [&] { alone.begin_stage(StreamStage{video_bounds}, StreamStage{audio_bounds}); },
        "a stage with video for a transformer without video",
        "made without video tokens, so its stages have no video");
    const Buffer latent =
        gpu.new_buffer(static_cast<std::size_t>(kVideoTokens * kSizes.latent) * 2,
                       runtime::Storage::shared, runtime::Residency::activations, "video latent");
    test::expect_refused(
        [&] {
            alone.begin_stage(StreamStage{}, StreamStage{audio_bounds});
            runtime::CommandBuffer commands = gpu.begin("transformer test: video latent");
            alone.encode_patchify(commands,
                                  runtime::view(latent, DType::f16, {kVideoTokens, kSizes.latent}));
        },
        "a video latent for a transformer without video",
        "made without video tokens, so it patchifies no video latent");
    test::expect_refused(
        [&] {
            const Transformer silent(gpu, kernels, weights,
                                     TransformerShape{kVideoTokens, kAudioTokens, 0, kContext});
        },
        "video tokens without context rows",
        "the shape gives the video both tokens and context rows, or neither");
    test::expect_refused(
        [&] { const Transformer empty(gpu, kernels, weights, TransformerShape{0, 0, 0, 0}); },
        "a shape of no tokens", "the shape needs video tokens, audio tokens or both");
}

// What block 0 leaves in each stream for a conditioned step with an optional coherence step, and
// the coherence the block recorded.
struct CoherentRun {
    std::vector<float> video;
    std::vector<float> audio;
    std::optional<ltx2::CoherenceGains> gains;
};

CoherentRun run_coherent(runtime::Gpu& gpu, Transformer& transformer, const Buffer& video_context,
                         const Buffer& audio_context, std::int64_t context,
                         const std::vector<float>& video_bounds, std::span<const float> mask,
                         const std::vector<_Float16>& video_x, const std::vector<_Float16>& audio_x,
                         const ltx2::CoherenceStep* coherence) {
    const std::vector<float> audio_bounds =
        audio_times(static_cast<std::int64_t>(audio_x.size()) / kSizes.audio);
    transformer.begin_stage(StreamStage{video_bounds, mask}, StreamStage{audio_bounds});
    runtime::CommandBuffer step = gpu.begin("transformer test: coherent step");
    StreamStep video{0.8f, runtime::view(video_context, DType::f16, {context, kSizes.video})};
    video.coherence = coherence;
    transformer.encode_step(
        step, video,
        StreamStep{0.55f, runtime::view(audio_context, DType::f16, {context, kSizes.audio})});
    gpu.wait(gpu.commit(step));
    write_hidden(transformer.video(), video_x);
    write_hidden(transformer.audio(), audio_x);
    runtime::CommandBuffer block = gpu.begin("transformer test: coherent block 0");
    transformer.encode_block(block, 0);
    gpu.wait(gpu.commit(block));
    return {read_hidden(transformer.video(), video_x.size()),
            read_hidden(transformer.audio(), audio_x.size()), transformer.coherence_gains()};
}

// Temporal coherence on block 0 of a conditioned step: a 4 x 3 x 4 grid whose first frame holds an
// anchor at strength 0.75 (mask 0.25), then a condition block's 3 x 4 tokens at strength 1 (mask
// 0) appended at pixel frame 9. Made with coherence, a step without it gives the bits of a
// transformer made without. With it, over the grid's 48 tokens in windows of 3 frames and the whole
// clip, block 0 meets the contract against the reference whose self-attention update is the gain
// times the gate, the gain the reference's own from its queries and keys in double, the block's
// record within 2e-3 of it, about four FP16 roundings of the queries and keys; with scale every
// token takes the gain, with keep the generated ones alone, the conditioning tokens' outputs then
// the bits of the step without coherence, and the CFI scale's to the bit. Steps the transformer
// cannot take are refused. Returns the scaled step's outputs, whose bits full barriers must not
// change.
std::array<std::vector<std::byte>, 2> check_coherence(
    runtime::Gpu& gpu, const kernels::ProductKernels& kernels, const TransformerWeights& weights,
    const test::Checkpoint& checkpoint, const Buffer& video_context_buffer,
    const Buffer& audio_context_buffer, const std::vector<_Float16>& video_context,
    const std::vector<_Float16>& audio_context) {
    constexpr std::int64_t kFrames = 4, kHeight = 3, kWidth = 4;
    constexpr std::int64_t kBase = kFrames * kHeight * kWidth, kTokens = kBase + kHeight * kWidth;
    constexpr std::int64_t kAudioTokens = 12, kContext = 9;
    std::vector<float> mask(kTokens, 1.0f);
    std::fill(mask.begin(), mask.begin() + kHeight * kWidth, 0.25f);
    std::fill(mask.begin() + kBase, mask.end(), 0.0f);
    const std::vector<float> bounds = with_appended(kFrames, kHeight, kWidth, 9);
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(kTokens * kSizes.video), 0.0f, 1.0f, 95);
    const std::vector<_Float16> audio_x =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), 0.0f, 1.0f, 96);
    const TransformerShape shape{kTokens, kAudioTokens, kContext, kContext, 3};
    Transformer plain(gpu, kernels, weights, shape);
    Transformer coherent(gpu, kernels, weights, shape, TransformerOptions{.coherence = true});
    const auto run = [&](Transformer& transformer, const ltx2::CoherenceStep* step) {
        return run_coherent(gpu, transformer, video_context_buffer, audio_context_buffer, kContext,
                            bounds, mask, video_x, audio_x, step);
    };
    const CoherentRun off = run(plain, nullptr);
    const CoherentRun idle = run(coherent, nullptr);
    KINOMTL_EXPECT(same_bits(idle.video, off.video) && same_bits(idle.audio, off.audio) &&
                       !idle.gains && !off.gains,
                   "made with coherence, a step without it gives the bits of a transformer made "
                   "without, and records nothing");

    const ltx2::VideoLatentShape grid{kFrames, kHeight, kWidth};
    const Reference ref{checkpoint};
    const std::string b = test::kLtxPrefix + "transformer_blocks.0.";
    const TransformerConfig config = weights.config();
    // The reference of a step with `coherence`, its CFI and gain filled in.
    const auto reference = [&](RefCoherence& coherence) {
        StreamReference v{"",
                          "ff.",
                          kSizes.video,
                          kSizes.video_heads,
                          kSizes.video / kSizes.video_heads,
                          kTokens,
                          kContext,
                          doubles(video_x),
                          doubles(video_context),
                          scaled(bounds, 3, config.video_max_pos),
                          3,
                          {},
                          {},
                          {}};
        StreamReference a{"audio_",
                          "audio_ff.",
                          kSizes.audio,
                          kSizes.audio_heads,
                          kSizes.audio / kSizes.audio_heads,
                          kAudioTokens,
                          kContext,
                          doubles(audio_x),
                          doubles(audio_context),
                          scaled(audio_times(kAudioTokens), 1, std::array{config.audio_max_pos}),
                          1,
                          {},
                          {},
                          {}};
        // The distinct masks in order of first appearance: 0.25, 1, 0.
        std::vector<double> timesteps;
        for (const float m : {0.25f, 1.0f, 0.0f}) {
            const float t = m * 0.8f;
            timesteps.push_back(static_cast<double>(t * 1000.0f));
        }
        std::vector<int> token(kTokens, 1);
        std::fill(token.begin(), token.begin() + kHeight * kWidth, 0);
        std::fill(token.begin() + kBase, token.end(), 2);
        set_rows(ref, b, v, a, timesteps, token, static_cast<double>(0.8f * 1000.0f),
                 static_cast<double>(0.55f * 1000.0f));
        run_reference(ref, b, v, a, &coherence);
        return std::pair{v.x, a.x};
    };
    const auto added = [](const std::vector<float>& out, const std::vector<_Float16>& in) {
        Values values(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            values[i] = static_cast<double>(out[i]) - static_cast<double>(in[i]);
        }
        return values;
    };
    const auto exact = [](const Values& out, const std::vector<_Float16>& in) {
        Values values(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            values[i] = out[i] - static_cast<double>(in[i]);
        }
        return values;
    };
    std::array<std::vector<std::byte>, 2> bits;
    std::optional<ltx2::CoherenceGains> scale_gains;
    struct Mode {
        const char* name;
        std::int64_t window;
        bool keep;
    };
    for (const Mode mode :
         {Mode{"3-frame windows, scale", 3, false}, Mode{"3-frame windows, keep", 3, true},
          Mode{"the whole clip, scale", 0, false}}) {
        const ltx2::CoherenceStep step{
            .tau = 1.0, .window = mode.window, .keep_conditions = mode.keep, .grid = grid};
        const CoherentRun on = run(coherent, &step);
        RefCoherence coherence{.tau = step.tau,
                               .window = mode.window,
                               .frames = kFrames,
                               .positions = kHeight * kWidth,
                               .scaled = {!mode.keep, true, !mode.keep}};
        const auto [video, audio] = reference(coherence);
        const std::string label = std::string("block 0 with coherence over ") + mode.name;
        expect_contract(added(on.video, video_x), exact(video, video_x), label + ", video");
        expect_contract(added(on.audio, audio_x), exact(audio, audio_x), label + ", audio");
        const double recorded = on.gains ? on.gains->gains[0] : 0.0;
        std::println("{}: gain {:.6f}, the reference's {:.6f}, CFI {:.6f}, the reference's {:.6f}",
                     label, recorded, coherence.gain, on.gains ? on.gains->cfi[0] : 0.0f,
                     coherence.cfi);
        KINOMTL_EXPECT(on.gains && on.gains->tau == step.tau && on.gains->gains.size() == 1 &&
                           coherence.gain > 1.1 &&
                           std::abs(recorded - coherence.gain) <= 2e-3 * coherence.gain,
                       label +
                           ": the block records a gain above 1 within 2e-3 of the "
                           "reference's, " +
                           std::to_string(recorded) + " against " + std::to_string(coherence.gain));
        if (mode.keep) {
            bool kept = true;
            for (std::int64_t t = 0; t < kTokens; ++t) {
                if (mask[static_cast<std::size_t>(t)] == 1.0f) {
                    continue;
                }
                for (std::int64_t n = 0; n < kSizes.video; ++n) {
                    const auto at = static_cast<std::size_t>(t * kSizes.video + n);
                    kept = kept && std::bit_cast<std::uint32_t>(on.video[at]) ==
                                       std::bit_cast<std::uint32_t>(off.video[at]);
                }
            }
            KINOMTL_EXPECT(kept && scale_gains &&
                               std::bit_cast<std::uint32_t>(on.gains->cfi[0]) ==
                                   std::bit_cast<std::uint32_t>(scale_gains->cfi[0]),
                           label +
                               ": the conditioning tokens keep the bits of the step without "
                               "coherence, and the CFI is scale's to the bit");
        } else if (mode.window == 3) {
            scale_gains = on.gains;
            const auto video_bytes = test::as_bytes(on.video);
            const auto audio_bytes = test::as_bytes(on.audio);
            bits = {std::vector<std::byte>(video_bytes.begin(), video_bytes.end()),
                    std::vector<std::byte>(audio_bytes.begin(), audio_bytes.end())};
        }
    }

    // Steps the transformer cannot take.
    const auto refused_step = [&](Transformer& transformer, const ltx2::CoherenceStep* video_step,
                                  const ltx2::CoherenceStep* audio_step) {
        transformer.begin_stage(StreamStage{bounds, mask}, StreamStage{audio_times(kAudioTokens)});
        StreamStep video{0.8f,
                         runtime::view(video_context_buffer, DType::f16, {kContext, kSizes.video})};
        StreamStep audio{0.55f,
                         runtime::view(audio_context_buffer, DType::f16, {kContext, kSizes.audio})};
        video.coherence = video_step;
        audio.coherence = audio_step;
        runtime::CommandBuffer commands = gpu.begin("transformer test: coherence refused");
        transformer.encode_step(commands, video, audio);
    };
    const ltx2::CoherenceStep good{.tau = 1.0, .window = 3, .grid = grid};
    const ltx2::CoherenceStep zero{.tau = 0.0, .window = 3, .grid = grid};
    const ltx2::CoherenceStep even{.tau = 1.0, .window = 4, .grid = grid};
    const ltx2::CoherenceStep past{.tau = 1.0, .window = 3, .grid = {6, kHeight, kWidth}};
    const ltx2::CoherenceStep single{.tau = 1.0, .window = 3, .grid = {1, kHeight, kWidth}};
    const ltx2::CoherenceStep turned{.tau = 1.0, .window = 3, .grid = {kFrames, kWidth, kHeight}};
    test::expect_refused([&] { refused_step(plain, &good, nullptr); },
                         "a coherence step on a transformer made without it",
                         "made without temporal coherence");
    test::expect_refused([&] { refused_step(coherent, &zero, nullptr); },
                         "a coherence step at tau 0", "finite and above 0");
    test::expect_refused([&] { refused_step(coherent, &even, nullptr); }, "an even window",
                         "odd number of latent frames");
    test::expect_refused([&] { refused_step(coherent, &past, nullptr); },
                         "a grid past the stage's tokens", "two latent frames or more within");
    test::expect_refused([&] { refused_step(coherent, &single, nullptr); }, "a grid of one frame",
                         "two latent frames or more within");
    test::expect_refused([&] { refused_step(coherent, &turned, nullptr); },
                         "a grid the tokens do not begin with", "frame-by-frame order");
    test::expect_refused([&] { refused_step(coherent, nullptr, &good); }, "coherence on the audio",
                         "the video's only");
    return bits;
}

struct BlockBits {
    std::array<std::vector<std::byte>, 6> outputs;
    bool operator==(const BlockBits&) const = default;
};

std::vector<std::byte> bits_of(const runtime::Signal& hidden) {
    const auto bytes = hidden.host
                           .subspan(0, static_cast<std::size_t>(hidden.length * hidden.channels) *
                                           runtime::dtype_size(hidden.dtype))
                           .read();
    return {bytes.begin(), bytes.end()};
}

BlockBits check_block(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const std::filesystem::path& directory) {
    BlockBits bits;
    const std::filesystem::path path = directory / "ltx_block.safetensors";
    const test::Checkpoint checkpoint =
        test::write_checkpoint(path, test::ltx_entries(kSizes, false, false), 2025);
    const runtime::SafetensorsFile file(path);
    const TransformerConfig config = TransformerConfig::ltx(file);
    const TransformerWeights weights(gpu, kernels, file, config);

    // A 2 x 4 x 5 latent grid of video tokens; audio tokens 40 ms apart; nine text-context rows
    // for each stream.
    constexpr std::int64_t kVideoTokens = 40, kAudioTokens = 12, kContext = 9;
    const std::vector<float> video_bounds = video_grid(2, 4, 5);
    const std::vector<float> audio_bounds = audio_times(kAudioTokens);
    const std::vector<_Float16> video_context =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 81);
    const std::vector<_Float16> audio_context =
        test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 82);
    const std::vector<_Float16> video_x =
        test::normal_f16(static_cast<std::size_t>(kVideoTokens * kSizes.video), 0.0f, 1.0f, 83);
    const std::vector<_Float16> audio_x =
        test::normal_f16(static_cast<std::size_t>(kAudioTokens * kSizes.audio), 0.0f, 1.0f, 84);
    const Buffer video_context_buffer = upload(gpu, video_context, "video context");
    const Buffer audio_context_buffer = upload(gpu, audio_context, "audio context");
    const float video_sigma = 0.8f, audio_sigma = 0.55f;

    // Over F16 hidden states, as an FP16 transformer would keep them.
    Transformer transformer(gpu, kernels, weights,
                            TransformerShape{kVideoTokens, kAudioTokens, kContext, kContext},
                            TransformerOptions{.hidden_states = DType::f16});
    transformer.begin_stage(StreamStage{video_bounds}, StreamStage{audio_bounds});
    runtime::CommandBuffer step = gpu.begin("transformer test: step");
    transformer.encode_step(step,
                            StreamStep{video_sigma, runtime::view(video_context_buffer, DType::f16,
                                                                  {kContext, kSizes.video})},
                            StreamStep{audio_sigma, runtime::view(audio_context_buffer, DType::f16,
                                                                  {kContext, kSizes.audio})});
    gpu.wait(gpu.commit(step));
    transformer.video().host.copy_from(std::as_bytes(std::span(video_x)));
    transformer.audio().host.copy_from(std::as_bytes(std::span(audio_x)));
    runtime::CommandBuffer block = gpu.begin("transformer test: block 0");
    transformer.encode_block(block, 0);
    gpu.wait(gpu.commit(block));
    bits.outputs[0] = bits_of(transformer.video());
    bits.outputs[1] = bits_of(transformer.audio());

    const Reference ref{checkpoint};
    const std::string b = test::kLtxPrefix + "transformer_blocks.0.";
    const double video_t = static_cast<double>(video_sigma * 1000.0f);
    const double audio_t = static_cast<double>(audio_sigma * 1000.0f);
    StreamReference v{"",
                      "ff.",
                      kSizes.video,
                      kSizes.video_heads,
                      kSizes.video / kSizes.video_heads,
                      kVideoTokens,
                      kContext,
                      doubles(video_x),
                      doubles(video_context),
                      scaled(video_bounds, 3, config.video_max_pos),
                      3,
                      {},
                      {},
                      {}};
    StreamReference a{"audio_",
                      "audio_ff.",
                      kSizes.audio,
                      kSizes.audio_heads,
                      kSizes.audio / kSizes.audio_heads,
                      kAudioTokens,
                      kContext,
                      doubles(audio_x),
                      doubles(audio_context),
                      scaled(audio_bounds, 1, std::array{config.audio_max_pos}),
                      1,
                      {},
                      {},
                      {}};
    set_rows(ref, b, v, a, {video_t}, {}, video_t, audio_t);
    run_reference(ref, b, v, a);

    std::array<Values, 2> exact_added, half_added;
    for (StreamReference* s : {&v, &a}) {
        const bool video = s == &v;
        const auto out =
            (video ? transformer.video().host : transformer.audio().host).values<_Float16>();
        const std::vector<_Float16>& in = video ? video_x : audio_x;
        Values& added = half_added[video ? 0 : 1];
        Values& exact = exact_added[video ? 0 : 1];
        added.resize(in.size());
        exact.resize(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            added[i] = static_cast<double>(out[i]) - static_cast<double>(in[i]);
            exact[i] = s->x[i] - static_cast<double>(in[i]);
        }
        expect_contract(added, exact, video ? "block 0, video" : "block 0, audio");
    }

    // The same block over F32 hidden states, the default, from the same inputs.
    Transformer wide(gpu, kernels, weights,
                     TransformerShape{kVideoTokens, kAudioTokens, kContext, kContext});
    KINOMTL_EXPECT(wide.hidden_dtype() == DType::f32 && wide.video().dtype == DType::f32 &&
                       wide.audio().dtype == DType::f32,
                   "both streams' hidden states are F32 by default");
    wide.begin_stage(StreamStage{video_bounds}, StreamStage{audio_bounds});
    runtime::CommandBuffer wide_step = gpu.begin("transformer test: F32 hidden states, step");
    wide.encode_step(wide_step,
                     StreamStep{video_sigma, runtime::view(video_context_buffer, DType::f16,
                                                           {kContext, kSizes.video})},
                     StreamStep{audio_sigma, runtime::view(audio_context_buffer, DType::f16,
                                                           {kContext, kSizes.audio})});
    gpu.wait(gpu.commit(wide_step));
    write_hidden(wide.video(), video_x);
    write_hidden(wide.audio(), audio_x);
    runtime::CommandBuffer wide_block = gpu.begin("transformer test: F32 hidden states, block 0");
    wide.encode_block(wide_block, 0);
    gpu.wait(gpu.commit(wide_block));
    bits.outputs[2] = bits_of(wide.video());
    bits.outputs[3] = bits_of(wide.audio());
    for (const bool video : {true, false}) {
        const std::vector<_Float16>& in = video ? video_x : audio_x;
        const std::vector<float> out = read_hidden(video ? wide.video() : wide.audio(), in.size());
        Values added(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            added[i] = static_cast<double>(out[i]) - static_cast<double>(in[i]);
        }
        const Values& exact = exact_added[video ? 0 : 1];
        const std::string name =
            std::string("block 0 over F32 hidden states, ") + (video ? "video" : "audio");
        const double wide_rms = expect_contract(added, exact, name).rms_ratio;
        const double half_rms = contract_measures(half_added[video ? 0 : 1], exact).rms_ratio;
        KINOMTL_EXPECT(wide_rms < half_rms, name + ": " + std::to_string(wide_rms) +
                                                " of the exact addition's RMS "
                                                "off, not closer than FP16 hidden states' " +
                                                std::to_string(half_rms));
    }
    check_rank26(gpu, kernels, weights, video_context_buffer, audio_context_buffer, kAudioTokens,
                 kContext);
    check_sparse(gpu, kernels, weights, video_context_buffer, audio_context_buffer, kAudioTokens,
                 kContext);
    check_self_attention_biases(gpu, kernels, weights, video_context_buffer, audio_context_buffer,
                                kAudioTokens, kContext);
    check_conditioned(gpu, kernels, weights, checkpoint, video_context_buffer, audio_context_buffer,
                      video_context, audio_context);
    check_output_conditioned(gpu, kernels, weights, checkpoint, video_context_buffer,
                             audio_context_buffer);
    check_rank26_projections(gpu, kernels, weights, video_context_buffer, audio_context_buffer,
                             kAudioTokens, kContext);
    check_builds_ahead(gpu, weights, video_context_buffer, audio_context_buffer, kAudioTokens,
                       kContext);
    check_video_only(gpu, kernels, file, weights, checkpoint, video_context_buffer,
                     audio_context_buffer, video_context, audio_context);
    check_audio_only(gpu, kernels, file, weights, checkpoint, video_context_buffer,
                     audio_context_buffer, video_context, audio_context);
    const auto coherent = check_coherence(gpu, kernels, weights, checkpoint, video_context_buffer,
                                          audio_context_buffer, video_context, audio_context);
    bits.outputs[4] = coherent[0];
    bits.outputs[5] = coherent[1];

    // The keyframe marker needs the learned embedding, which this checkpoint lacks, as LTX-2.3's.
    bool marker_refused = false;
    try {
        const ltx2::TokenRange marked[] = {{0, 4}};
        wide.begin_stage(StreamStage{video_bounds, {}, marked}, StreamStage{audio_bounds});
    } catch (const Error& error) {
        marker_refused =
            std::string(error.what()).find("keyframe marker needs LTX-2.5") != std::string::npos;
    }
    KINOMTL_EXPECT(marker_refused,
                   "a keyframe marker on a transformer without the learned "
                   "embedding is refused");
    test::expect_refused(
        [&] {
            runtime::CommandBuffer commands = gpu.begin("transformer test: step without a stage");
            wide.encode_step(commands,
                             StreamStep{video_sigma, runtime::view(video_context_buffer, DType::f16,
                                                                   {kContext, kSizes.video})},
                             StreamStep{audio_sigma, runtime::view(audio_context_buffer, DType::f16,
                                                                   {kContext, kSizes.audio})});
        },
        "a step after a refused stage", "a step needs its stage first");
    return bits;
}

}  // namespace

int main() {
    return kinomtl::test::run("transformer", [] {
        std::optional<BlockBits> without;
        for (const bool full_barriers : {false, true}) {
            const test::TemporaryDirectory directory;
            runtime::Gpu gpu;
            gpu.set_full_barriers(full_barriers);
            const kernels::ProductKernels kernels(gpu);
            std::println("transformer full barriers: {}", full_barriers);
            const BlockBits bits = check_block(gpu, kernels, directory.path);
            if (without) {
                KINOMTL_EXPECT(bits == *without,
                               "a barrier before every dispatch changes a bit of block 0's "
                               "outputs: a dispatch reads what another has not finished writing");
            }
            without = bits;
        }
    });
}
