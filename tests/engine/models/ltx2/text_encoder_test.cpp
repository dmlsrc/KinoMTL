// LTX's text conditioning after Gemma on a small checkpoint of its structure against the same
// network in double. The Gemma file holds the feature projection over 49 states of 64 features,
// the transformer file the two connectors, the video's 2 blocks of 2 heads of 128 and the
// audio's 3 blocks of 2 heads of 64, with 32 registers, and the metadata that configures them,
// RoPE's theta and largest position off their defaults. The context has 96 rows, so the 37 prompt
// tokens leave 59 to the registers, tiled from row 0. Both contexts, and the projection alone,
// meet the oracle contract's measures at bounds of 2^-8 against the reference: per-token RMS
// normalization of every state, the exact scale factors, the projections with their biases; then
// per block the unweighted norm, gated attention with the weighted query and key norms over the
// whole width and split RoPE over the rows, the GELU feed-forward, and the final unweighted norm.
// FP16 states meet it too, and so do FP16 residual streams, though F32 ones end closer to the
// reference. The connectors run from the projection's outputs give the full
// encoding's bits. Settings a file leaves out take their defaults. Misshapen states and
// settings of variants the encoder does not run are refused, and so is a state that is not
// finite, as a context that is not finite.
#include "engine/models/ltx2/text_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <random>
#include <source_location>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/models/ltx2/layer_reference.hpp"
#include "tests/engine/models/ltx2/text_encoder_fixture.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"
#include "tests/support/oracle_contract.hpp"

namespace {

using namespace kinomtl;
using ltx2::TextContext;
using ltx2::TextEncoder;
using ltx2::TextEncoderConfig;
using runtime::DType;
using test::gelu_tanh;
using Values = std::vector<double>;

using Stream = test::ConnectorShape;
const Stream& kVideo = test::kVideoConnector;
const Stream& kAudio = test::kAudioConnector;
constexpr int kHidden = 64, kStates = 49, kRegisters = test::kConnectorRegisters, kRows = 96,
              kMaxPosition = 128;
constexpr std::int64_t kTokens = 37, kMaxTokens = 40;
constexpr double kTheta = 5000.0, kEps = 1e-5, kFeatureEps = 1e-6;
constexpr double kBound = 1.0 / 256.0;

using Settings = test::ConnectorSettings;

Settings ltx_settings() { return test::connector_settings(kHidden); }

std::string block_name(const Stream& s, int block, const std::string& rest) {
    return test::connector_block_name(s, block, rest);
}

test::Checkpoint write_transformer(const std::filesystem::path& path, const Settings* settings,
                                   std::uint64_t seed, int audio_blocks = kAudio.blocks) {
    return test::write_connectors(path, settings, seed, audio_blocks);
}

test::Checkpoint write_gemma(const std::filesystem::path& path) {
    return test::write_checkpoint(path, test::projection_entries(kHidden, kStates), 49);
}

using test::fp16;

struct Reference {
    const test::Checkpoint& gemma;
    const test::Checkpoint& transformer;

    const Values& values(const std::string& name) const {
        const auto found = gemma.values.find(name);
        return found != gemma.values.end() ? found->second : transformer.values.at(name);
    }

    // x W^T + b over `rows` rows, W rounded to FP16 as the bind keeps it.
    Values affine(const Values& x, std::int64_t rows, const std::string& name) const {
        return test::linear_fp16(x, rows, values(name + ".weight"), &values(name + ".bias"));
    }
};

// RMSNorm over rows of `width`, times the weight rounded to FP16 when there is one.
Values rms(const Values& x, std::int64_t width, const Values* weight) {
    return test::rms_rows(x, width, kEps, weight, 0.0, true);
}

// The projection of states [49][tokens][64] to one stream's width.
Values project(const Reference& ref, const std::vector<float>& states, const Stream& s) {
    const std::int64_t width = std::int64_t{kHidden} * kStates;
    const double factor = std::sqrt(static_cast<double>(s.dim) / kHidden);
    Values features(static_cast<std::size_t>(kTokens * width));
    for (int l = 0; l < kStates; ++l) {
        for (std::int64_t t = 0; t < kTokens; ++t) {
            const auto row = std::span(states).subspan(
                static_cast<std::size_t>((l * kTokens + t) * kHidden), kHidden);
            double squares = 0.0;
            for (int h = 0; h < kHidden; ++h) {
                squares += static_cast<double>(row[h]) * row[h];
            }
            const double inverse = 1.0 / std::sqrt(squares / kHidden + kFeatureEps);
            for (int h = 0; h < kHidden; ++h) {
                features[static_cast<std::size_t>(t * width + h * kStates + l)] =
                    row[h] * inverse * factor;
            }
        }
    }
    return ref.affine(features, kTokens, s.projection);
}

// Split-half RoPE on each head of a row of `heads` heads of `dim`: pair i of head h, features
// i and i + dim / 2, turns by row r's position 2 r / 128 - 1 times frequency h * dim / 2 + i of
// theta^(k / (count - 1)) * pi / 2 over the row's count = heads * dim / 2 pairs, in F32.
void rope(Values& x, std::int64_t rows, int heads, int dim) {
    const int count = heads * dim / 2;
    for (std::int64_t r = 0; r < rows; ++r) {
        const double position = 2.0 * static_cast<double>(r) / kMaxPosition - 1.0;
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < dim / 2; ++i) {
                const int k = h * dim / 2 + i;
                const auto frequency = static_cast<float>(
                    std::pow(kTheta, static_cast<double>(k) / (count - 1)) * (M_PI / 2.0));
                const double angle = position * static_cast<double>(frequency);
                const auto at = static_cast<std::size_t>((r * heads + h) * dim + i);
                const auto partner = at + static_cast<std::size_t>(dim / 2);
                const double a = x[at], b = x[partner];
                x[at] = a * std::cos(angle) - b * std::sin(angle);
                x[partner] = a * std::sin(angle) + b * std::cos(angle);
            }
        }
    }
}

// One connector over the projection's rows and the registers: its context [96, dim].
Values connect(const Reference& ref, const Stream& s, const Values& projected) {
    const std::int64_t d = s.dim;
    Values x(static_cast<std::size_t>(kRows * d));
    const Values& registers = ref.values(s.prefix + "learnable_registers");
    for (std::int64_t r = 0; r < kRows; ++r) {
        for (std::int64_t n = 0; n < d; ++n) {
            x[static_cast<std::size_t>(r * d + n)] =
                r < kTokens ? projected[static_cast<std::size_t>(r * d + n)]
                            : registers[static_cast<std::size_t>((r % kRegisters) * d + n)];
        }
    }
    for (int b = 0; b < s.blocks; ++b) {
        const auto name = [&](const std::string& rest) { return block_name(s, b, rest); };
        const Values n = rms(x, d, nullptr);
        const Values logits = ref.affine(n, kRows, name("attn1.to_gate_logits"));
        const Values v = ref.affine(n, kRows, name("attn1.to_v"));
        Values q = rms(ref.affine(n, kRows, name("attn1.to_q")), d,
                       &ref.values(name("attn1.q_norm.weight")));
        Values k = rms(ref.affine(n, kRows, name("attn1.to_k")), d,
                       &ref.values(name("attn1.k_norm.weight")));
        rope(q, kRows, s.heads, s.head_dim);
        rope(k, kRows, s.heads, s.head_dim);
        Values attended(x.size(), 0.0);
        const double scale = 1.0 / std::sqrt(static_cast<double>(s.head_dim));
        for (int h = 0; h < s.heads; ++h) {
            for (std::int64_t i = 0; i < kRows; ++i) {
                Values p(static_cast<std::size_t>(kRows));
                double largest = -INFINITY, total = 0.0;
                for (std::int64_t j = 0; j < kRows; ++j) {
                    double score = 0.0;
                    for (int e = 0; e < s.head_dim; ++e) {
                        score += q[static_cast<std::size_t>(i * d + h * s.head_dim + e)] *
                                 k[static_cast<std::size_t>(j * d + h * s.head_dim + e)];
                    }
                    p[static_cast<std::size_t>(j)] = score * scale;
                    largest = std::max(largest, score * scale);
                }
                for (double& value : p) {
                    value = std::exp(value - largest);
                    total += value;
                }
                const double gate =
                    2.0 / (1.0 + std::exp(-logits[static_cast<std::size_t>(i * s.heads + h)]));
                for (int e = 0; e < s.head_dim; ++e) {
                    double sum = 0.0;
                    for (std::int64_t j = 0; j < kRows; ++j) {
                        sum += p[static_cast<std::size_t>(j)] *
                               v[static_cast<std::size_t>(j * d + h * s.head_dim + e)];
                    }
                    attended[static_cast<std::size_t>(i * d + h * s.head_dim + e)] =
                        sum / total * gate;
                }
            }
        }
        const Values out = ref.affine(attended, kRows, name("attn1.to_out.0"));
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += out[i];
        }
        Values inner = ref.affine(rms(x, d, nullptr), kRows, name("ff.net.0.proj"));
        for (double& value : inner) {
            value = gelu_tanh(value);
        }
        const Values down = ref.affine(inner, kRows, name("ff.net.2"));
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += down[i];
        }
    }
    return rms(x, d, nullptr);
}

using test::read_doubles;

// Checks the contract's measures and returns the normalized RMS distance.
double expect_contract(const Values& candidate, const Values& reference, const std::string& name,
                       std::source_location where = std::source_location::current()) {
    return test::expect_contract(candidate, reference, name, kBound, where).rms_ratio;
}

using test::expect_refused;

void check_config(const TextEncoderConfig& c) {
    KINOMTL_EXPECT(c.gemma_hidden == kHidden && c.gemma_states == kStates &&
                       c.max_position == kMaxPosition && c.theta == kTheta &&
                       c.eps == static_cast<float>(kEps) && c.context_rows == 1024,
                   "the encoder's settings read from the metadata");
    for (const auto& [connector, s] :
         {std::pair{&c.video, &kVideo}, std::pair{&c.audio, &kAudio}}) {
        KINOMTL_EXPECT(connector->dim == s->dim && connector->heads == s->heads &&
                           connector->head_dim == s->head_dim && connector->blocks == s->blocks &&
                           connector->registers == kRegisters && connector->prefix == s->prefix,
                       s->prefix + " settings read from the metadata");
    }
}

// Settings a file leaves out take their defaults: the audio connector's blocks, heads and head
// width those of the video's (the width 64 without a video head width), RoPE's theta 10,000 and
// largest position 4,096, and norm_eps 1e-6.
void check_config_defaults(const std::filesystem::path& directory) {
    const auto parsed = [&](const Settings& settings, int audio_blocks, const char* file) {
        const std::filesystem::path path = directory / file;
        write_transformer(path, &settings, 3, audio_blocks);
        return TextEncoderConfig::ltx(runtime::SafetensorsFile(path));
    };
    const auto without = [](std::initializer_list<const char*> names) {
        Settings settings = ltx_settings();
        for (const char* name : names) {
            settings.erase(name);
        }
        return settings;
    };
    const TextEncoderConfig blocks = parsed(without({"audio_connector_num_layers"}), kVideo.blocks,
                                            "default_blocks.safetensors");
    KINOMTL_EXPECT(blocks.audio.blocks == kVideo.blocks, "the audio blocks default to the video's");
    Settings one_head = without({"audio_connector_attention_head_dim"});
    one_head["audio_connector_num_attention_heads"] = "1";
    const TextEncoderConfig head_dim = parsed(one_head, kAudio.blocks, "default_dim.safetensors");
    KINOMTL_EXPECT(head_dim.audio.head_dim == kVideo.head_dim && head_dim.audio.heads == 1,
                   "the audio head width defaults to the video's");
    const TextEncoderConfig heads = parsed(without({"audio_connector_num_attention_heads"}),
                                           kAudio.blocks, "default_heads.safetensors");
    KINOMTL_EXPECT(heads.audio.heads == kVideo.heads, "the audio heads default to the video's");
    const TextEncoderConfig widths =
        parsed(without({"connector_attention_head_dim", "audio_connector_attention_head_dim"}),
               kAudio.blocks, "default_widths.safetensors");
    KINOMTL_EXPECT(widths.video.head_dim == 128 && widths.audio.head_dim == 64,
                   "without a video head width, the heads are 128 and 64 wide");
    const TextEncoderConfig rope =
        parsed(without({"positional_embedding_theta", "connector_positional_embedding_max_pos",
                        "norm_eps"}),
               kAudio.blocks, "default_rope.safetensors");
    KINOMTL_EXPECT(rope.theta == 10000.0 && rope.max_position == 4096 && rope.eps == 1e-6f,
                   "RoPE's theta and largest position and norm_eps default");
}

// Settings the reader refuses, each in a transformer file of its own.
void check_config_refusals(const std::filesystem::path& directory) {
    const auto changed = [](std::string name, std::string value) {
        Settings settings = ltx_settings();
        settings[name] = std::move(value);
        return settings;
    };
    const std::vector<std::pair<std::string, Settings>> cases = {
        {"split RoPE alone", changed("rope_type", "\"interleaved\"")},
        {"float64 RoPE frequencies alone", changed("frequencies_precision", "\"float32\"")},
        {"connectors without head gates", changed("connector_apply_gated_attention", "false")},
        {"connectors without feed-forward biases", changed("connector_ff_bias", "false")},
        {"connectors without an output norm", changed("connector_norm_output", "false")},
        {"no embeddings connector", changed("use_embeddings_connector", "false")},
        {"a projection after the connectors", changed("caption_proj_before_connector", "false")},
        {"more blocks than the file has", changed("connector_num_layers", "3")},
        {"registers the file does not have", changed("connector_num_learnable_registers", "16")},
        {"heads that do not make up the width", changed("connector_num_attention_heads", "4")},
        {"two position axes", changed("connector_positional_embedding_max_pos", "[128, 64]")},
        {"a block count as text", changed("connector_num_layers", "\"2\"")},
        {"an epsilon as text", changed("norm_eps", "\"1e-5\"")},
        {"a boolean as text", changed("connector_norm_output", "\"true\"")},
    };
    int index = 0;
    for (const auto& [what, settings] : cases) {
        const std::filesystem::path path =
            directory / ("refused_" + std::to_string(index++) + ".safetensors");
        write_transformer(path, &settings, 5);
        expect_refused([&] { TextEncoderConfig::ltx(runtime::SafetensorsFile(path)); }, what);
    }
    const std::filesystem::path bare = directory / "no_config.safetensors";
    write_transformer(bare, nullptr, 5);
    expect_refused([&] { TextEncoderConfig::ltx(runtime::SafetensorsFile(bare)); },
                   "a file without a config");
}

runtime::Buffer states_buffer(runtime::Gpu& gpu, const std::vector<float>& values, DType dtype) {
    runtime::Buffer buffer =
        gpu.new_buffer(values.size() * runtime::dtype_size(dtype), runtime::Storage::shared,
                       runtime::Residency::activations, "states");
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (dtype == DType::f32) {
            buffer.bytes().store<float>(i, values[i]);
        } else {
            buffer.bytes().store<_Float16>(i, static_cast<_Float16>(values[i]));
        }
    }
    return buffer;
}

}  // namespace

int main() {
    return test::run("text_encoder", [] {
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        test::TemporaryDirectory directory;
        const std::filesystem::path gemma_path = directory.path / "gemma.safetensors";
        const std::filesystem::path transformer_path = directory.path / "transformer.safetensors";
        const test::Checkpoint gemma_checkpoint = write_gemma(gemma_path);
        const Settings settings = ltx_settings();
        const test::Checkpoint transformer_checkpoint =
            write_transformer(transformer_path, &settings, 2026);
        const runtime::SafetensorsFile gemma(gemma_path);
        const runtime::SafetensorsFile transformer(transformer_path);
        TextEncoderConfig config = TextEncoderConfig::ltx(transformer);
        check_config(config);
        config.context_rows = kRows;

        // Gemma's states, each layer's rows at a scale of their own, as they grow with depth.
        std::vector<float> states(static_cast<std::size_t>(kStates * kTokens * kHidden));
        std::mt19937_64 generator(7);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (std::size_t i = 0; i < states.size(); ++i) {
            const auto layer = static_cast<float>(i / (kTokens * kHidden));
            states[i] = normal(generator) * (0.25f + layer * 0.5f);
        }
        // One row as small as the feature norm's epsilon, which then matters.
        for (int h = 0; h < kHidden; ++h) {
            states[static_cast<std::size_t>((3 * kTokens + 5) * kHidden + h)] =
                normal(generator) * 1e-3f;
        }
        const Reference ref{gemma_checkpoint, transformer_checkpoint};
        const Values video_projection = project(ref, states, kVideo);
        const Values audio_projection = project(ref, states, kAudio);
        const Values video_context = connect(ref, kVideo, video_projection);
        const Values audio_context = connect(ref, kAudio, audio_projection);

        // A family of its own, so its first encode would build whatever the encoder did not
        // build ahead.
        const kernels::ProductKernels own(gpu);
        TextEncoder encoder(gpu, own, gemma, transformer, config, kMaxTokens);
        const runtime::Buffer f32_states = states_buffer(gpu, states, DType::f32);
        const runtime::TensorView f32_view =
            runtime::view(f32_states, DType::f32, {kStates, kTokens, kHidden});
        encoder.wait_for_pipelines();
        const std::uint64_t built = runtime::pipeline_builds();
        const TextContext context = encoder.encode(f32_view);
        KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                       "an encode builds no pipeline, " +
                           std::to_string(runtime::pipeline_builds() - built) + " built");
        {
            // Another family of its own, which the static list builds before the encoder is
            // made: its making and first encode then build no product.
            const kernels::ProductKernels ahead(gpu);
            runtime::run_concurrently(TextEncoder::pipeline_builds(gpu, ahead, config, DType::f32));
            const std::uint64_t products = runtime::pipeline_builds("product");
            TextEncoder early(gpu, ahead, gemma, transformer, config, kMaxTokens);
            (void)early.encode(f32_view);
            KINOMTL_EXPECT(runtime::pipeline_builds("product") == products,
                           "after the static list, an encoder's making and encode build no "
                           "product, " +
                               std::to_string(runtime::pipeline_builds("product") - products) +
                               " built");
        }
        KINOMTL_EXPECT(context.rows == kRows, "the context has the configured rows");
        const double video_f32 = expect_contract(
            read_doubles(runtime::view(context.video, DType::f16, {kRows, kVideo.dim})),
            video_context, "video context");
        const double audio_f32 = expect_contract(
            read_doubles(runtime::view(context.audio, DType::f16, {kRows, kAudio.dim})),
            audio_context, "audio context");

        // The projection alone, then the connectors from its outputs.
        const runtime::Buffer video_out =
            test::shared(gpu, static_cast<std::size_t>(kTokens * kVideo.dim) * 4, "projection");
        const runtime::Buffer audio_out =
            test::shared(gpu, static_cast<std::size_t>(kTokens * kAudio.dim) * 4, "projection");
        const runtime::TensorView video_view =
            runtime::view(video_out, DType::f32, {kTokens, kVideo.dim});
        const runtime::TensorView audio_view =
            runtime::view(audio_out, DType::f32, {kTokens, kAudio.dim});
        encoder.project(f32_view, video_view, audio_view);
        expect_contract(read_doubles(video_view), video_projection, "video projection");
        expect_contract(read_doubles(audio_view), audio_projection, "audio projection");
        const TextContext connected = encoder.connect(video_view, audio_view);
        KINOMTL_EXPECT(
            std::ranges::equal(connected.video.bytes().read().first(context.video.size()),
                               context.video.bytes().read().first(context.video.size())) &&
                std::ranges::equal(connected.audio.bytes().read().first(context.audio.size()),
                                   context.audio.bytes().read().first(context.audio.size())),
            "the connectors from the projection's outputs give the encoding's bits");

        const runtime::Buffer f16_states = states_buffer(gpu, states, DType::f16);
        const TextContext from_f16 =
            encoder.encode(runtime::view(f16_states, DType::f16, {kStates, kTokens, kHidden}));
        expect_contract(
            read_doubles(runtime::view(from_f16.video, DType::f16, {kRows, kVideo.dim})),
            video_context, "video context from FP16 states");
        expect_contract(
            read_doubles(runtime::view(from_f16.audio, DType::f16, {kRows, kAudio.dim})),
            audio_context, "audio context from FP16 states");

        // The streams in FP16: within the contract too, their own bits, and farther from the
        // reference than F32 streams.
        TextEncoder half(gpu, kernels, gemma, transformer, config, kMaxTokens,
                         {.stream = DType::f16});
        const TextContext from_half = half.encode(f32_view);
        const double video_f16 = expect_contract(
            read_doubles(runtime::view(from_half.video, DType::f16, {kRows, kVideo.dim})),
            video_context, "video context, FP16 streams");
        const double audio_f16 = expect_contract(
            read_doubles(runtime::view(from_half.audio, DType::f16, {kRows, kAudio.dim})),
            audio_context, "audio context, FP16 streams");
        KINOMTL_EXPECT(
            !std::ranges::equal(from_half.video.bytes().read().first(context.video.size()),
                                context.video.bytes().read().first(context.video.size())),
            "FP16 streams give their own bits");
        KINOMTL_EXPECT(video_f32 < video_f16 && audio_f32 < audio_f16,
                       "F32 streams end closer to the reference than FP16 ones");
        half.project(f32_view, video_view, audio_view);
        expect_contract(read_doubles(video_view), video_projection,
                        "video projection, FP16 streams");
        expect_refused(
            [&] {
                TextEncoder(gpu, kernels, gemma, transformer, config, kMaxTokens,
                            {.stream = DType::bf16});
            },
            "BF16 streams");

        // Refusals: states of the wrong shape or more tokens than the encoder was made for,
        // projections of different rows, and an encoder for more tokens than the context holds.
        const runtime::Buffer large = gpu.new_buffer(
            static_cast<std::size_t>(kStates * (kMaxTokens + 1) * kHidden) * 4,
            runtime::Storage::shared, runtime::Residency::activations, "large states");
        const auto states_of = [&](std::int64_t states, std::int64_t tokens, std::int64_t width) {
            return runtime::view(large, DType::f32, {states, tokens, width});
        };
        expect_refused([&] { encoder.encode(states_of(kStates - 1, kTokens, kHidden)); },
                       "48 states");
        expect_refused([&] { encoder.encode(states_of(kStates, kTokens, kHidden - 4)); },
                       "states of 60 features");
        expect_refused([&] { encoder.encode(states_of(kStates, kMaxTokens + 1, kHidden)); },
                       "more tokens than the encoder was made for");
        expect_refused(
            [&] {
                encoder.connect(video_view,
                                runtime::view(audio_out, DType::f32, {kTokens - 1, kAudio.dim}));
            },
            "projections of different rows");
        expect_refused([&] { TextEncoder(gpu, kernels, gemma, transformer, config, kRows + 1); },
                       "an encoder for more tokens than the context holds");
        check_config_defaults(directory.path);
        check_config_refusals(directory.path);

        // A state that is not finite, as an overflowing Gemma's would be: the context is refused.
        std::vector<float> broken = states;
        broken[0] = std::numeric_limits<float>::infinity();
        const runtime::Buffer broken_states = states_buffer(gpu, broken, DType::f32);
        std::string refusal;
        try {
            (void)encoder.encode(
                runtime::view(broken_states, DType::f32, {kStates, kTokens, kHidden}));
        } catch (const Error& error) {
            refusal = error.what();
        }
        KINOMTL_EXPECT(refusal.contains("a text context value is not finite"),
                       "a state that is not finite is refused: " + refusal);
    });
}
