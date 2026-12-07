// The layer tap: a tape copies the sampled tokens' rows of each tap, one token from each of its
// equal spans, and every row of an all-rows tap, bit for bit, and writes rows.tsv, taps.tsv,
// taps.bin and taps.done in the documented layout; it refuses a directory that does not exist or
// already holds a tape, too few tokens, rows that are not the step's tokens, and a tap given twice
// in a block. Over a small checkpoint, a denoising stage taped through the transformer ends at the
// bits of the same stage untaped, and its tape holds the first step alone: each block's seven taps
// in order, then the output head's under the block count.
#include "engine/models/ltx2/layer_tap.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using kernels::NoiseStream;
using ltx2::LayerTap;
using runtime::Buffer;
using runtime::DType;
using runtime::Signal;
using test::snapshot;
using test::upload;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 2};
constexpr ltx2::VideoLatentShape kVideo{3, 2, 2};
constexpr std::int64_t kAudioTokens = 5, kContext = 9;

// A line of taps.tsv.
struct Entry {
    int block = 0;
    std::string tap;
    std::int64_t rows = 0, width = 0;
    std::string dtype;
    std::uint64_t offset = 0;
};

std::string read_text(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

// taps.tsv's entries after its header, which it checks.
std::vector<Entry> read_index(const std::filesystem::path& directory) {
    std::istringstream text(read_text(directory / "taps.tsv"));
    std::string header;
    std::getline(text, header);
    KINOMTL_EXPECT(header == "block\ttap\trows\twidth\tdtype\toffset", "taps.tsv's header");
    std::vector<Entry> entries;
    Entry e;
    while (text >> e.block >> e.tap >> e.rows >> e.width >> e.dtype >> e.offset) {
        entries.push_back(e);
    }
    return entries;
}

// rows.tsv's tokens, slot by slot, after its header, which it checks.
std::vector<std::int64_t> read_rows(const std::filesystem::path& directory) {
    std::istringstream text(read_text(directory / "rows.tsv"));
    std::string header;
    std::getline(text, header);
    KINOMTL_EXPECT(header == "slot\ttoken", "rows.tsv's header");
    std::vector<std::int64_t> tokens;
    std::int64_t slot = 0, token = 0;
    while (text >> slot >> token) {
        KINOMTL_EXPECT(slot == static_cast<std::int64_t>(tokens.size()),
                       "rows.tsv's slots count up");
        tokens.push_back(token);
    }
    return tokens;
}

// Each sampled token lies in its own span: slot i of `count` among `tokens` in
// [i * tokens / count, (i + 1) * tokens / count).
bool in_spans(const std::vector<std::int64_t>& sampled, std::int64_t tokens) {
    const auto count = static_cast<std::int64_t>(sampled.size());
    for (std::int64_t i = 0; i < count; ++i) {
        const std::int64_t token = sampled[static_cast<std::size_t>(i)];
        if (token < i * tokens / count || token >= (i + 1) * tokens / count) {
            return false;
        }
    }
    return true;
}

// FP16 bits for row `row`, column `column`: a normal number of an exponent by row and a mantissa
// by column, so that every value of a [rows < 20, columns < 1024] matrix differs.
std::uint16_t value_bits(std::int64_t row, std::int64_t column) {
    return static_cast<std::uint16_t>(((row + 5) << 10) | column);
}

std::vector<std::uint16_t> matrix(std::int64_t rows, std::int64_t columns) {
    std::vector<std::uint16_t> values;
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t c = 0; c < columns; ++c) {
            values.push_back(value_bits(r, c));
        }
    }
    return values;
}

Signal rows_of(const Buffer& buffer, std::int64_t rows, std::int64_t columns) {
    return Signal::in(buffer, DType::f16, rows, columns);
}

// The tape's bytes as FP16 bits.
std::vector<std::uint16_t> tape_bits(const std::filesystem::path& directory) {
    std::vector<std::uint16_t> bits(std::filesystem::file_size(directory / "taps.bin") / 2);
    std::ifstream file(directory / "taps.bin", std::ios::binary);
    file.read(reinterpret_cast<char*>(bits.data()),
              static_cast<std::streamsize>(bits.size() * sizeof(std::uint16_t)));
    return bits;
}

void gather(runtime::Gpu& gpu) {
    constexpr std::int64_t kTokens = 10, kWidth = 300, kSample = 4, kRows = 3;
    const Buffer source = upload(gpu, matrix(kTokens, kWidth), "tap source");
    const Buffer context = upload(gpu, matrix(kRows, kWidth), "tap context");
    const test::TemporaryDirectory directory;
    const std::filesystem::path tape = directory.path / "tape";

    test::expect_refused([&] { LayerTap(gpu, tape, kSample); }, "a directory that does not exist",
                         "does not exist");
    std::filesystem::create_directory(tape);
    test::expect_refused([&] { LayerTap(gpu, tape, 0); }, "a tape of no rows", "at least one");
    LayerTap tap(gpu, tape, kSample);
    {
        // Before a step begins, a tap does nothing.
        runtime::CommandBuffer commands = gpu.begin("tap: before");
        tap.tap(commands, "x", rows_of(source, kTokens, kWidth));
        gpu.wait(gpu.commit(commands));
        KINOMTL_EXPECT(!tap.taping() && !std::filesystem::exists(tape / "taps.bin"),
                       "a tap before the step writes nothing");
    }
    test::expect_refused([&] { tap.begin_step(kSample - 1); }, "fewer tokens than sampled rows",
                         "fewer than the 4");
    tap.begin_step(kTokens);
    KINOMTL_EXPECT(tap.taping() && !tap.done(), "the step is being taped");
    test::expect_refused([&] { LayerTap(gpu, tape, kSample); }, "a directory that holds a tape",
                         "already exists");
    {
        runtime::CommandBuffer commands = gpu.begin("tap: block 0");
        test::expect_refused([&] { tap.tap(commands, "x", rows_of(source, kTokens - 1, kWidth)); },
                             "rows that are not the step's tokens",
                             "not the step's 10 video tokens");
        tap.tap(commands, "x", rows_of(source, kTokens, kWidth));
        tap.tap(commands, "ctx", rows_of(context, kRows, kWidth), true);
        test::expect_refused([&] { tap.tap(commands, "x", rows_of(source, kTokens, kWidth)); },
                             "a tap given twice in a block", "twice");
        tap.after_commit(0, gpu.commit(commands));
    }
    tap.finish();
    KINOMTL_EXPECT(!tap.taping() && tap.done(), "the tape is complete");

    const std::vector<std::int64_t> sampled = read_rows(tape);
    KINOMTL_EXPECT(sampled.size() == kSample && in_spans(sampled, kTokens),
                   "rows.tsv holds a token from each of four equal spans");
    const std::vector<Entry> index = read_index(tape);
    constexpr std::uint64_t kBytes = (kSample + kRows) * kWidth * 2;
    KINOMTL_EXPECT(index.size() == 2 && index[0].block == 0 && index[0].tap == "x" &&
                       index[0].rows == kSample && index[0].width == kWidth &&
                       index[0].dtype == "f2" && index[0].offset == 0 && index[1].tap == "ctx" &&
                       index[1].rows == kRows && index[1].width == kWidth &&
                       index[1].offset == kSample * kWidth * 2,
                   "taps.tsv lists each tap's block, rows, width, dtype and offset");
    KINOMTL_EXPECT(read_text(tape / "taps.done") == "bytes\t" + std::to_string(kBytes) + "\n",
                   "taps.done gives the tape's bytes");
    const std::vector<std::uint16_t> bits = tape_bits(tape);
    bool sampled_rows = bits.size() == kBytes / 2;
    for (std::int64_t slot = 0; sampled_rows && slot < kSample; ++slot) {
        for (std::int64_t c = 0; c < kWidth; ++c) {
            sampled_rows =
                sampled_rows && bits[static_cast<std::size_t>(slot * kWidth + c)] ==
                                    value_bits(sampled[static_cast<std::size_t>(slot)], c);
        }
    }
    KINOMTL_EXPECT(sampled_rows, "the sampled tap holds each sampled token's row, bit for bit");
    bool every_row = bits.size() == kBytes / 2;
    for (std::int64_t r = 0; every_row && r < kRows; ++r) {
        for (std::int64_t c = 0; c < kWidth; ++c) {
            every_row = every_row && bits[static_cast<std::size_t>((kSample + r) * kWidth + c)] ==
                                         value_bits(r, c);
        }
    }
    KINOMTL_EXPECT(every_row, "the all-rows tap holds every row, bit for bit");
}

void denoise_stage(runtime::Gpu& gpu) {
    const test::TemporaryDirectory directory;
    const std::filesystem::path path = directory.path / "ltx.safetensors";
    test::write_checkpoint(path, test::ltx_entries(kSizes, false, true), 2026);
    const kernels::ProductKernels kernels(gpu);
    const runtime::SafetensorsFile file(path);
    const ltx2::TransformerWeights weights(gpu, kernels, file, ltx2::TransformerConfig::ltx(file));
    const std::int64_t tokens = kVideo.tokens();
    ltx2::Transformer transformer(gpu, kernels, weights,
                                  ltx2::TransformerShape{tokens, kAudioTokens, kContext, kContext});
    ltx2::Denoiser denoiser(gpu, transformer, tokens, kAudioTokens, kSizes.latent);
    const kernels::TorchMpsNormal normal(gpu);
    const std::vector<float> video_positions = ltx2::video_positions(kVideo, 24.0);
    const std::vector<float> audio_positions = ltx2::audio_positions(kAudioTokens);
    const Buffer video_context = upload(
        gpu, test::normal_f16(static_cast<std::size_t>(kContext * kSizes.video), 0.0f, 1.0f, 3),
        "video context");
    const Buffer audio_context = upload(
        gpu, test::normal_f16(static_cast<std::size_t>(kContext * kSizes.audio), 0.0f, 1.0f, 4),
        "audio context");
    // Stage 2's three Euler steps from zero latents: their video and audio after it.
    const auto stage = [&] {
        const Buffer video = upload(
            gpu, std::vector<std::uint16_t>(static_cast<std::size_t>(tokens * kSizes.latent)),
            "video latent");
        const Buffer audio = upload(
            gpu, std::vector<std::uint16_t>(static_cast<std::size_t>(kAudioTokens * kSizes.latent)),
            "audio latent");
        const ltx2::DenoiseStreams streams{
            runtime::view(video, DType::f16, {tokens, kSizes.latent}),
            runtime::view(audio, DType::f16, {kAudioTokens, kSizes.latent}),
            video_positions,
            audio_positions,
            runtime::view(video_context, DType::f16, {kContext, kSizes.video}),
            runtime::view(audio_context, DType::f16, {kContext, kSizes.audio})};
        NoiseStream initial(normal, 7);
        denoiser.stage(streams, ltx2::kStage2Sigmas, Sampler::euler, initial, nullptr);
        std::vector<std::uint16_t> out = snapshot<std::uint16_t>(video);
        const std::vector<std::uint16_t> sound = snapshot<std::uint16_t>(audio);
        out.insert(out.end(), sound.begin(), sound.end());
        return out;
    };
    const std::vector<std::uint16_t> untaped = stage();

    constexpr std::int64_t kSample = 5;
    const std::filesystem::path tape = directory.path / "tape";
    std::filesystem::create_directory(tape);
    LayerTap tap(gpu, tape, kSample);
    transformer.set_layer_tap(&tap);
    const std::vector<std::uint16_t> taped = stage();
    transformer.set_layer_tap(nullptr);
    KINOMTL_EXPECT(taped == untaped, "a taped stage ends at the bits of the stage untaped");
    KINOMTL_EXPECT(tap.done(), "the stage completed its tape");

    const std::vector<std::int64_t> sampled = read_rows(tape);
    KINOMTL_EXPECT(sampled.size() == kSample && in_spans(sampled, tokens),
                   "rows.tsv holds a video token from each of five equal spans");
    const std::int64_t inner = weights.block(0).attn1->shape.inner();
    struct Expected {
        std::string tap;
        std::int64_t rows, width;
    };
    const std::vector<Expected> block_taps = {
        {"a1_in", kSample, kSizes.video},  {"a1_out", kSample, inner},
        {"a2_q", kSample, kSizes.video},   {"a2_ctx", kContext, kSizes.video},
        {"a2_out", kSample, inner},        {"ff_in", kSample, kSizes.video},
        {"ff_h", kSample, kSizes.video_ff}};
    std::vector<Entry> expected;
    std::uint64_t offset = 0;
    const auto add = [&](int block, const Expected& e) {
        expected.push_back({block, e.tap, e.rows, e.width, "f2", offset});
        offset += static_cast<std::uint64_t>(e.rows * e.width) * 2;
    };
    for (int block = 0; block < kSizes.blocks; ++block) {
        for (const Expected& e : block_taps) {
            add(block, e);
        }
    }
    add(kSizes.blocks, {"out_in", kSample, kSizes.video});
    const std::vector<Entry> index = read_index(tape);
    bool same = index.size() == expected.size();
    for (std::size_t i = 0; same && i < index.size(); ++i) {
        const Entry &a = index[i], &b = expected[i];
        same = a.block == b.block && a.tap == b.tap && a.rows == b.rows && a.width == b.width &&
               a.dtype == b.dtype && a.offset == b.offset;
    }
    KINOMTL_EXPECT(same,
                   "the tape holds the first step alone: each block's seven taps, then the "
                   "output head's");
    KINOMTL_EXPECT(std::filesystem::file_size(tape / "taps.bin") == offset &&
                       read_text(tape / "taps.done") == "bytes\t" + std::to_string(offset) + "\n",
                   "taps.bin holds the listed bytes, which taps.done gives");
}

}  // namespace

int main() {
    return test::run("layer_tap", [] {
        runtime::Gpu gpu;
        gather(gpu);
        denoise_stage(gpu);
    });
}
