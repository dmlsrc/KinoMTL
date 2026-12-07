// LTX's Gemma models on small checkpoints of their structures against the same networks in
// double: LTX-2.5's Gemma 4 in one file, and LTX-2.3's Gemma 3 in a folder of two shards with
// layer 3 split between them, as Hugging Face folders split the real one's layers. Each has 7
// layers, so layer 5 attends fully, and 4 query heads over 2 key and value heads of 256 features;
// Gemma 4's full layer has heads of 512 and 1 key head that is also its values. Their
// configurations are read from the files. The forward runs 37 tokens with a sliding window of 16,
// so the window binds. Each layer, run on the forward's own input to it, adds what the reference
// layer in double adds to within the oracle contract's measures at bounds of 2^-8: the input norm,
// the projections, the per-head query and key norms, RoPE, causal grouped-query attention, the
// post-attention norm, the GELU-gated feed-forward and the post-feed-forward norm; Gemma 4's
// unweighted value norm, proportional RoPE on the full layer, unscaled scores and the layer's
// scalar; Gemma 3's norms by 1 plus their weights, RoPE over every pair with the full layer's
// positions divided by 8, and scores scaled by 1/16. The embedding is the table's row times the
// embedding scale, and the last state the final norm of the last layer's output. A layer run alone
// gives the forward's bits, the split layer too. Over F32 hidden states, the default, Gemma 4's
// last state comes closer to the reference's own chain than over FP16 ones. Ids past the
// vocabulary, more tokens than the activations hold, a tensor in two shards, a folder without
// weights, one generation's configuration of the other's files, and Gemma 3 with FP16 hidden
// states, whose real residual stream leaves FP16's range, are refused. An embedding of infinities,
// as a broken checkpoint might hold, is refused as hidden states that are not finite.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <print>
#include <string>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/gemma.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/models/ltx2/gemma_fixture.hpp"
#include "tests/engine/models/ltx2/layer_reference.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"
#include "tests/support/oracle_contract.hpp"

namespace {

using namespace kinomtl;
using ltx2::Gemma;
using ltx2::GemmaConfig;
using ltx2::GemmaFiles;
using ltx2::GemmaOptions;
using runtime::DType;
using test::gelu_tanh;
using Values = std::vector<double>;

constexpr std::int64_t kTokens = 37;
constexpr int kWindow = 16;
constexpr double kEps = 1e-6;

using test::fp16;

test::Checkpoint write_gemma4(const std::filesystem::path& path, const test::GemmaShape& shape) {
    std::map<std::string, float> fill;
    return test::write_checkpoint(path, test::gemma_entries(shape, fill), 2024, fill);
}

struct Reference {
    const test::GemmaShape& shape;
    const test::Checkpoint& checkpoint;
    float embedding_scale;

    const Values& values(const std::string& name) const { return checkpoint.values.at(name); }
    const Values& layer(int l, const std::string& rest) const {
        return values(test::gemma_layer_name(shape, l, rest));
    }
    // Gemma 3's norms scale by 1 plus their weights.
    double norm_offset() const { return shape.gemma3 ? 1.0 : 0.0; }

    // x W^T over `rows` rows, W rounded to FP16 as the bind keeps it.
    Values linear(const Values& x, std::int64_t rows, const Values& w) const {
        return test::linear_fp16(x, rows, w);
    }
};

// RMSNorm over rows of `width`, times the weight plus `offset` when there is one (`half` rounds
// that to FP16, as the per-head norm weights are kept).
Values rms(const Values& x, std::int64_t width, const Values* weight, double offset = 0.0,
           bool half = false) {
    return test::rms_rows(x, width, kEps, weight, offset, half);
}

Values add(const Values& a, const Values& b) {
    Values out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + b[i];
    }
    return out;
}

// Split-half RoPE on each head of `dim` of a token's row: pair i, features i and i + dim / 2,
// turns by the token's position divided by `divisor` times base^(-2 i / dim) for the first
// `active` pairs.
void rope(Values& x, std::int64_t tokens, int heads, int dim, double base, int active,
          double divisor) {
    for (std::int64_t t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < active; ++i) {
                const auto frequency =
                    static_cast<float>(1.0 / std::pow(base, 2.0 * i / dim) / divisor);
                const double angle = static_cast<double>(t) * static_cast<double>(frequency);
                const auto at = static_cast<std::size_t>((t * heads + h) * dim + i);
                const auto partner = at + static_cast<std::size_t>(dim / 2);
                const double a = x[at], b = x[partner];
                x[at] = a * std::cos(angle) - b * std::sin(angle);
                x[partner] = a * std::sin(angle) + b * std::cos(angle);
            }
        }
    }
}

// One layer on input x [tokens, hidden]: its output in double.
Values layer(const Reference& ref, const Values& x, int l) {
    const test::GemmaShape& s = ref.shape;
    const bool full = (l + 1) % 6 == 0;
    const int dim = full ? s.global_head_dim : s.head_dim;
    const int kv = full ? s.global_kv_heads : s.kv_heads;
    const double offset = ref.norm_offset();
    const auto w = [&](const std::string& rest) { return &ref.layer(l, rest); };
    const Values xn = rms(x, s.hidden, w("input_layernorm.weight"), offset);
    Values q = ref.linear(xn, kTokens, ref.layer(l, "self_attn.q_proj.weight"));
    const Values raw_k = ref.linear(xn, kTokens, ref.layer(l, "self_attn.k_proj.weight"));
    q = rms(q, dim, w("self_attn.q_norm.weight"), offset, true);
    Values k = rms(raw_k, dim, w("self_attn.k_norm.weight"), offset, true);
    Values v;
    if (s.gemma3) {
        v = ref.linear(xn, kTokens, ref.layer(l, "self_attn.v_proj.weight"));
    } else {
        v = rms(full ? raw_k : ref.linear(xn, kTokens, ref.layer(l, "self_attn.v_proj.weight")),
                dim, nullptr);
    }
    const double base = full ? 1e6 : 1e4;
    const int active = full && !s.gemma3 ? dim / 8 : dim / 2;
    const double divisor = full && s.gemma3 ? 8.0 : 1.0;
    rope(q, kTokens, s.heads, dim, base, active, divisor);
    rope(k, kTokens, kv, dim, base, active, divisor);
    const double scale = s.gemma3 ? 1.0 / 16.0 : 1.0;
    Values attended(static_cast<std::size_t>(kTokens * s.heads * dim), 0.0);
    for (int h = 0; h < s.heads; ++h) {
        const int g = h / (s.heads / kv);
        for (std::int64_t i = 0; i < kTokens; ++i) {
            const std::int64_t first = full ? 0 : std::max<std::int64_t>(0, i - kWindow + 1);
            Values p;
            double largest = -std::numeric_limits<double>::infinity();
            for (std::int64_t j = first; j <= i; ++j) {
                double score = 0.0;
                for (int d = 0; d < dim; ++d) {
                    score += q[static_cast<std::size_t>((i * s.heads + h) * dim + d)] *
                             k[static_cast<std::size_t>((j * kv + g) * dim + d)];
                }
                p.push_back(score * scale);
                largest = std::max(largest, score * scale);
            }
            double total = 0.0;
            for (double& value : p) {
                value = std::exp(value - largest);
                total += value;
            }
            for (int d = 0; d < dim; ++d) {
                double sum = 0.0;
                for (std::int64_t j = first; j <= i; ++j) {
                    sum += p[static_cast<std::size_t>(j - first)] / total *
                           v[static_cast<std::size_t>((j * kv + g) * dim + d)];
                }
                attended[static_cast<std::size_t>((i * s.heads + h) * dim + d)] = sum;
            }
        }
    }
    const Values o = ref.linear(attended, kTokens, ref.layer(l, "self_attn.o_proj.weight"));
    const Values mid = add(x, rms(o, s.hidden, w("post_attention_layernorm.weight"), offset));
    const Values xn2 = rms(mid, s.hidden, w("pre_feedforward_layernorm.weight"), offset);
    Values gate = ref.linear(xn2, kTokens, ref.layer(l, "mlp.gate_proj.weight"));
    const Values up = ref.linear(xn2, kTokens, ref.layer(l, "mlp.up_proj.weight"));
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = gelu_tanh(gate[i]) * up[i];
    }
    const Values down = ref.linear(gate, kTokens, ref.layer(l, "mlp.down_proj.weight"));
    Values out = add(mid, rms(down, s.hidden, w("post_feedforward_layernorm.weight"), offset));
    if (!s.gemma3) {
        const double scalar = ref.layer(l, "layer_scalar")[0];
        for (double& value : out) {
            value *= scalar;
        }
    }
    return out;
}

Values embedding(const Reference& ref, const std::vector<int>& ids) {
    const int hidden = ref.shape.hidden;
    const Values& table = ref.values(ref.shape.prefix() + "embed_tokens.weight");
    Values x(static_cast<std::size_t>(kTokens * hidden));
    for (std::int64_t t = 0; t < kTokens; ++t) {
        for (int h = 0; h < hidden; ++h) {
            x[static_cast<std::size_t>(t * hidden + h)] =
                table[static_cast<std::size_t>(ids[static_cast<std::size_t>(t)] * hidden + h)] *
                ref.embedding_scale;
        }
    }
    return x;
}

using test::contract_measures;
using test::expect_contract;
using test::read_doubles;

void expect_shape(const GemmaConfig& config, const test::GemmaShape& s, const std::string& name) {
    KINOMTL_EXPECT(config.heads == s.heads && config.kv_heads == s.kv_heads &&
                       config.global_kv_heads == s.global_kv_heads &&
                       config.head_dim == s.head_dim &&
                       config.global_head_dim == s.global_head_dim && config.layers == s.layers &&
                       config.hidden == s.hidden && config.intermediate == s.intermediate &&
                       config.vocab == s.vocab && config.prefix == s.prefix(),
                   name + ": the configuration read from the files");
}

// Each layer's addition to its own input against the reference's, and the ends, then layers
// `alone` run alone; returns the last state's normalized RMS distance from the reference's own
// chain.
double check_forward(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                     const GemmaFiles& files, GemmaConfig config, const Reference& ref,
                     const std::vector<int>& ids, const Values& chain_last, DType hidden,
                     std::initializer_list<int> alone) {
    const test::GemmaShape& s = ref.shape;
    config.sliding_window = kWindow;
    const std::string mode = config.name + (hidden == DType::f32 ? " F32" : " FP16");
    // A family of its own, so its first forward would build whatever Gemma did not build ahead.
    const kernels::ProductKernels own(gpu);
    (void)kernels;
    Gemma gemma(gpu, own, files, config, 40, GemmaOptions{hidden});
    gemma.wait_for_pipelines();
    const std::uint64_t built = runtime::pipeline_builds();
    gemma.forward(ids);
    KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                   mode + ": a forward builds no pipeline, " +
                       std::to_string(runtime::pipeline_builds() - built) + " built");
    {
        // Another family of its own, which the static list builds before the model is made: its
        // making and first forward then build no product.
        const kernels::ProductKernels ahead(gpu);
        runtime::run_concurrently(Gemma::pipeline_builds(gpu, ahead, config, hidden));
        const std::uint64_t products = runtime::pipeline_builds("product");
        Gemma early(gpu, ahead, files, config, 40, GemmaOptions{hidden});
        early.forward(ids);
        KINOMTL_EXPECT(runtime::pipeline_builds("product") == products,
                       mode +
                           ": after the static list, a Gemma's making and forward build no "
                           "product, " +
                           std::to_string(runtime::pipeline_builds("product") - products) +
                           " built");
    }
    const Values state0 = read_doubles(gemma.state(0, kTokens));
    expect_contract(state0, embedding(ref, ids), mode + " embedding");
    for (int l = 0; l < s.layers; ++l) {
        const Values in = read_doubles(gemma.state(l, kTokens));
        const Values out = read_doubles(l + 1 < s.layers ? gemma.state(l + 1, kTokens)
                                                         : gemma.last_output(kTokens));
        const Values expected = layer(ref, in, l);
        Values added(in.size()), expected_added(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            added[i] = out[i] - in[i];
            expected_added[i] = expected[i] - in[i];
        }
        expect_contract(
            added, expected_added,
            mode + " layer " + std::to_string(l) + ((l + 1) % 6 == 0 ? " (full) adds" : " adds"));
    }
    const Values last = read_doubles(gemma.last_output(kTokens));
    const Values final_state = read_doubles(gemma.state(s.layers, kTokens));
    expect_contract(final_state,
                    rms(last, s.hidden, &ref.values(s.prefix() + "norm.weight"), ref.norm_offset()),
                    mode + " final norm");

    // Layers run alone on the forward's own inputs to them.
    for (const int l : alone) {
        const runtime::TensorView target =
            l + 1 < s.layers ? gemma.state(l + 1, kTokens) : gemma.last_output(kTokens);
        std::vector<std::byte> forward_bits(target.nbytes());
        std::ranges::copy(target.host.subspan(0, forward_bits.size()).read(), forward_bits.begin());
        gemma.run_layer(l, kTokens);
        KINOMTL_EXPECT(
            std::ranges::equal(forward_bits, target.host.subspan(0, forward_bits.size()).read()),
            mode + " layer " + std::to_string(l) + " run alone gives the forward's bits");
    }
    return contract_measures(read_doubles(gemma.last_output(kTokens)), chain_last).rms_ratio;
}

using test::expect_refused;

void check_refusals(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                    const GemmaFiles& gemma4, const GemmaFiles& gemma3,
                    const std::filesystem::path& directory) {
    Gemma gemma(gpu, kernels, gemma4, GemmaConfig::ltx25(gemma4), 8);
    const int vocab = gemma.config().vocab;
    expect_refused([&] { gemma.forward(std::vector<int>{1, 2, vocab}); },
                   "an id past the vocabulary");
    expect_refused([&] { gemma.forward(std::vector<int>(9, 1)); },
                   "more tokens than the activations hold");
    expect_refused([&] { gemma.forward(std::vector<int>{}); }, "no tokens");
    expect_refused([&] { GemmaConfig::ltx23(gemma4); }, "Gemma 3's configuration of Gemma 4");
    expect_refused(
        [&] { Gemma(gpu, kernels, gemma3, GemmaConfig::ltx23(gemma3), 8, {DType::f16}); },
        "Gemma 3 with FP16 hidden states, which its residual stream leaves");
    expect_refused([&] { GemmaConfig::ltx25(gemma3); }, "Gemma 4's configuration of Gemma 3");

    const std::filesystem::path twice = directory / "twice";
    std::filesystem::create_directories(twice);
    for (const char* shard :
         {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}) {
        test::write_checkpoint(twice / shard, {{"model.norm.weight", DType::bf16, {8}}}, 7);
    }
    expect_refused([&] { GemmaFiles files(twice); }, "a tensor in two shards");
    const std::filesystem::path empty = directory / "empty";
    std::filesystem::create_directories(empty);
    expect_refused([&] { GemmaFiles files(empty); }, "a folder without safetensors");
}

std::vector<int> prompt_ids(int vocab) {
    std::vector<int> ids(kTokens);
    for (std::int64_t t = 0; t < kTokens; ++t) {
        ids[static_cast<std::size_t>(t)] = static_cast<int>((t * 7 + 3) % vocab);
    }
    return ids;
}

// The reference's own chain from the embedding: its last layer's output.
Values chain(const Reference& ref, const std::vector<int>& ids) {
    Values x = embedding(ref, ids);
    for (int l = 0; l < ref.shape.layers; ++l) {
        x = layer(ref, x, l);
    }
    return x;
}

// An embedding of infinities: the forward refuses its hidden states.
void check_not_finite(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                      const std::filesystem::path& directory) {
    const test::GemmaShape shape;
    std::map<std::string, float> fill;
    std::vector<test::Entry> entries = test::gemma_entries(shape, fill);
    fill[shape.prefix() + "embed_tokens.weight"] = std::numeric_limits<float>::infinity();
    const std::filesystem::path path = directory / "infinite_gemma4.safetensors";
    test::write_checkpoint(path, std::move(entries), 2024, fill);
    const GemmaFiles files(path);
    const std::vector<int> ids = prompt_ids(shape.vocab);
    Gemma gemma(gpu, kernels, files, GemmaConfig::ltx25(files),
                static_cast<std::int64_t>(ids.size()));
    std::string refusal;
    try {
        gemma.forward(ids);
    } catch (const Error& error) {
        refusal = error.what();
    }
    KINOMTL_EXPECT(refusal.contains("a hidden state is not finite"),
                   "an embedding of infinities is refused: " + refusal);
}

}  // namespace

int main() {
    return test::run("gemma_model", [] {
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        test::TemporaryDirectory directory;

        // LTX-2.5's Gemma 4, over F32 and FP16 hidden states.
        const test::GemmaShape shape4;
        const test::Checkpoint checkpoint4 =
            write_gemma4(directory.path / "gemma4.safetensors", shape4);
        const GemmaFiles gemma4(directory.path / "gemma4.safetensors");
        const GemmaConfig config4 = GemmaConfig::ltx25(gemma4);
        expect_shape(config4, shape4, "Gemma 4");
        const Reference ref4{shape4, checkpoint4, config4.embedding_scale};
        const std::vector<int> ids4 = prompt_ids(shape4.vocab);
        const Values chain4 = chain(ref4, ids4);
        const double f32 =
            check_forward(gpu, kernels, gemma4, config4, ref4, ids4, chain4, DType::f32, {3, 5});
        const double f16 =
            check_forward(gpu, kernels, gemma4, config4, ref4, ids4, chain4, DType::f16, {3, 5});
        std::print(
            "Gemma 4's last output from the exact chain: rms {:.2e} over F32 hidden states, {:.2e} "
            "over FP16 ones\n",
            f32, f16);
        KINOMTL_EXPECT(f32 < f16, "F32 hidden states end closer to the exact chain");

        // LTX-2.3's Gemma 3 from its folder's two shards.
        const test::GemmaShape shape3 = test::gemma3_shape();
        const test::Checkpoint checkpoint3 =
            test::write_gemma3_folder(directory.path / "gemma3", shape3, 2025);
        const GemmaFiles gemma3(directory.path / "gemma3");
        KINOMTL_EXPECT(
            gemma3.shards().size() == 2 &&
                gemma3.shard_of(test::gemma_layer_name(shape3, 3, "self_attn.q_proj.weight")) ==
                    0 &&
                gemma3.shard_of(test::gemma_layer_name(shape3, 3, "mlp.up_proj.weight")) == 1,
            "Gemma 3's layer 3 is split between its two shards, in name order");
        const GemmaConfig config3 = GemmaConfig::ltx23(gemma3);
        expect_shape(config3, shape3, "Gemma 3");
        const Reference ref3{shape3, checkpoint3, config3.embedding_scale};
        const std::vector<int> ids3 = prompt_ids(shape3.vocab);
        check_forward(gpu, kernels, gemma3, config3, ref3, ids3, chain(ref3, ids3), DType::f32,
                      {3, 5});

        check_refusals(gpu, kernels, gemma4, gemma3, directory.path);
        check_not_finite(gpu, kernels, directory.path);
    });
}
