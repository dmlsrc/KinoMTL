// LTX's transformer bound through its first forward, on a small checkpoint of five blocks. Weights
// made with BlockBind::later hold the globals alone and refuse a block that is not bound yet,
// naming it. A streamed bind as the first step's block hook binds every block, in order, and the
// step gives the bits of the same step over weights bound before it, as does the next step with
// the hook kept; once the forward is done, the two stages the blocks were read into are freed. A
// block out of order is refused, naming the block bound next; a bind past the last block is
// refused; a streamed bind refuses weights that have a block bound; and an FP8 checkpoint's
// F8 blocks stream as they bind before a step. The streamed transformer binds every block of
// every step into one block's storage, with the bits of the steps over weights bound before them,
// BF16 and FP8 alike; its storage holds one block at a time, refusing any other by name, and its
// stages stay from one step to the next. Weights without the audio branch stream the video alone
// with its bits, through the first forward or every forward, staging none of the branch; weights
// without the video branch stream the audio alone the same way, staging the audio's own tensors.
#include "engine/models/ltx2/streamed_bind.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "tests/engine/models/ltx2/euler_step.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::BlockBind;
using ltx2::StreamedBind;
using ltx2::TransformerWeights;

constexpr test::LtxSizes kSizes{256, 2, 1024, 128, 2, 512, 32, 256, 5};
using Inputs = test::StepInputs;
using Stepper = test::EulerStepper;

// The bytes the activations' residency sets hold, where the stages live.
std::size_t activation_bytes(const runtime::Gpu& gpu) {
    std::size_t total = 0;
    for (const runtime::ResidencySetSize& set : gpu.residency_sets()) {
        total += set.residency == runtime::Residency::activations ? set.bytes : 0;
    }
    return total;
}

using test::thrown;

}  // namespace

int main() {
    return test::run("streamed_bind", [] {
        const test::TemporaryDirectory directory;
        const std::filesystem::path path = directory.path / "ltx.safetensors";
        test::write_checkpoint(path, test::ltx_entries(kSizes, false, true), 2027);
        runtime::Gpu gpu;
        const kernels::ProductKernels kernels(gpu);
        const runtime::SafetensorsFile file(path);
        const ltx2::TransformerConfig config = ltx2::TransformerConfig::ltx(file);
        Inputs in(gpu, kSizes);

        const TransformerWeights bound(gpu, kernels, file, config);
        Stepper bound_steps(gpu, kernels, bound, in);
        const std::vector<std::uint16_t> expected = bound_steps.step(nullptr);

        TransformerWeights later(gpu, kernels, file, config, nullptr, BlockBind::later);
        KINOMTL_EXPECT(
            later.bound_blocks() == 0 && later.global().patchify_proj->weight_bytes() > 0,
            "weights made to bind their blocks later hold the globals alone");
        const std::string unbound = thrown([&] { (void)later.block(0); });
        KINOMTL_EXPECT(
            unbound.find("transformer block 0 is not bound: 0 of 5 are") != std::string::npos,
            "a block not bound yet is refused by name, not \"" + unbound + "\"");
        Stepper streamed_steps(gpu, kernels, later, in);
        const std::size_t before = activation_bytes(gpu);
        StreamedBind streamed(gpu, file, later);
        KINOMTL_EXPECT(activation_bytes(gpu) > before,
                       "the streamed bind stages block 0 as it is made");
        const std::vector<std::uint16_t> first = streamed_steps.step(&streamed);
        KINOMTL_EXPECT(streamed.done() && later.bound_blocks() == kSizes.blocks &&
                           later.bytes() == bound.bytes(),
                       "the streamed bind bound every block through the first forward");
        KINOMTL_EXPECT(first == expected,
                       "the first step, binding its blocks as it runs them, gives the bits of the "
                       "step over weights bound before it");
        KINOMTL_EXPECT(activation_bytes(gpu) == before,
                       "the stages are freed once the forward is done: " +
                           std::to_string(activation_bytes(gpu)) + " bytes of activations, not " +
                           std::to_string(before));
        KINOMTL_EXPECT(streamed_steps.step(&streamed) == expected,
                       "the next step, the hook kept, gives the same bits");

        TransformerWeights other(gpu, kernels, file, config, nullptr, BlockBind::later);
        StreamedBind out_of_order(gpu, file, other);
        const std::string skipped = thrown([&] { out_of_order.before_block(1); });
        KINOMTL_EXPECT(skipped.find("binds block 0 next, not block 1") != std::string::npos &&
                           other.bound_blocks() == 0,
                       "a block out of order is refused, naming the next, not \"" + skipped + "\"");

        runtime::FileStage stage(gpu, file, runtime::Residency::activations);
        const std::string prefix = config.block_prefix(0);
        stage.read([&](const runtime::TensorInfo& t) {
            return std::string_view(t.name).starts_with(prefix);
        });
        const std::string past = thrown([&] {
            runtime::CommandBuffer commands = gpu.begin("past the last block");
            later.bind_block(commands, stage);
        });
        KINOMTL_EXPECT(
            past.find("every one of the transformer's 5 blocks is bound") != std::string::npos,
            "a bind past the last block is refused, not \"" + past + "\"");
        const std::string again = thrown([&] { const StreamedBind twice(gpu, file, later); });
        KINOMTL_EXPECT(again.find("5 are bound already") != std::string::npos,
                       "a streamed bind refuses weights with blocks bound, not \"" + again + "\"");

        // An FP8 checkpoint, its inner blocks' linears in F8 and the outer ones BF16: the blocks
        // decode in both of the bind's stages as they would for weights bound before the step.
        const std::filesystem::path f8_path = directory.path / "ltx_f8.safetensors";
        test::write_checkpoint(f8_path,
                               test::with_f8_blocks(test::ltx_entries(kSizes, false, true),
                                                    {1, 2, 3}, "ff.net.2.weight"),
                               2028);
        const runtime::SafetensorsFile f8_file(f8_path);
        const ltx2::TransformerConfig f8_config = ltx2::TransformerConfig::ltx(f8_file);
        const TransformerWeights f8_bound(gpu, kernels, f8_file, f8_config);
        Stepper f8_bound_steps(gpu, kernels, f8_bound, in);
        const std::vector<std::uint16_t> f8_expected = f8_bound_steps.step(nullptr);
        TransformerWeights f8_later(gpu, kernels, f8_file, f8_config, nullptr, BlockBind::later);
        Stepper f8_streamed_steps(gpu, kernels, f8_later, in);
        StreamedBind f8_streamed(gpu, f8_file, f8_later);
        KINOMTL_EXPECT(f8_streamed_steps.step(&f8_streamed) == f8_expected,
                       "an FP8 checkpoint's first step, binding its blocks as it runs them, gives "
                       "the bits of the step over its weights bound before it");
        KINOMTL_EXPECT(f8_expected != expected,
                       "the FP8 checkpoint's step differs from the BF16 one's, so it ran");

        // The streamed transformer: every block bound in every forward into one block's storage.
        TransformerWeights streaming(gpu, kernels, file, config, nullptr, BlockBind::every_forward);
        const std::string none = thrown([&] { (void)streaming.block(0); });
        KINOMTL_EXPECT(
            streaming.streams() && streaming.next_block() == 0 &&
                none.find("transformer block 0 is not bound: the streamed weights hold no block") !=
                    std::string::npos,
            "streamed weights hold the globals alone before the first forward, not \"" + none +
                "\"");
        Stepper streaming_steps(gpu, kernels, streaming, in);
        const std::size_t streaming_before = activation_bytes(gpu);
        {
            StreamedBind streamer(gpu, file, streaming);
            for (int step = 1; step <= 3; ++step) {
                KINOMTL_EXPECT(streaming_steps.step(&streamer) == expected,
                               "step " + std::to_string(step) +
                                   " of the streamed transformer, binding every block as it "
                                   "runs it, gives the bits of the step over weights bound "
                                   "before it");
            }
            KINOMTL_EXPECT(!streamer.done() && streamer.report().blocks_bound == 3 * kSizes.blocks,
                           "the streamed transformer bound every block of each of three steps");
            const std::size_t block_bytes = bound.block(0).bytes();
            KINOMTL_EXPECT(streaming.bound_blocks() == 1 &&
                               streaming.bytes() == bound.bytes() - 4 * block_bytes,
                           "the streamed transformer's weights hold the globals and one block's "
                           "storage");
            const std::string held = thrown([&] { (void)streaming.block(1); });
            KINOMTL_EXPECT(
                held.find("transformer block 1 is not bound: the streamed weights hold block 4") !=
                    std::string::npos,
                "a block the storage does not hold is refused by name, not \"" + held + "\"");
            KINOMTL_EXPECT(activation_bytes(gpu) > streaming_before,
                           "the streamed transformer's stages stay from one step to the next");
            const std::string order = thrown([&] { streamer.before_block(2); });
            KINOMTL_EXPECT(
                order.find("binds block 0 next, not block 2") != std::string::npos,
                "a streamed block out of order is refused, naming the next, not \"" + order + "\"");
        }
        KINOMTL_EXPECT(activation_bytes(gpu) == streaming_before,
                       "the stages go with the streamed bind");

        // Without audio: the video alone over weights without the audio branch, bound through the
        // first forward or streamed through every forward, gives the bits of the video alone over
        // weights that hold the branch, bound before the step, and stages none of its bytes.
        Stepper alone_bound_steps(gpu, kernels, bound, in, false);
        const std::vector<std::uint16_t> alone = alone_bound_steps.step(nullptr);
        TransformerWeights alone_later(gpu, kernels, file, config, nullptr, BlockBind::later, {},
                                       ltx2::AudioWeights::skip);
        Stepper alone_streamed_steps(gpu, kernels, alone_later, in, false);
        StreamedBind alone_streamed(gpu, file, alone_later);
        KINOMTL_EXPECT(alone_streamed_steps.step(&alone_streamed) == alone && alone_streamed.done(),
                       "the video alone, binding blocks without the audio branch as it runs "
                       "them, gives the bits of the video alone over every weight bound before");
        // What stages of each block's tensors but the branch's hold: their runs, each on whole
        // pages.
        std::size_t video_staged = 0;
        for (int block = 0; block < kSizes.blocks; ++block) {
            runtime::FileStage block_stage(gpu, file, runtime::Residency::activations);
            const std::string block_prefix = config.block_prefix(block);
            block_stage.read([&](const runtime::TensorInfo& t) {
                return std::string_view(t.name).starts_with(block_prefix) &&
                       !ltx2::audio_branch(config, t.name);
            });
            video_staged += block_stage.staged_bytes();
        }
        KINOMTL_EXPECT(alone_streamed.report().staged_bytes == video_staged &&
                           video_staged < streamed.report().staged_bytes,
                       "the bind without the audio branch staged " +
                           std::to_string(alone_streamed.report().staged_bytes) +
                           " bytes, not the video's " + std::to_string(video_staged) +
                           ", which is less than the blocks' " +
                           std::to_string(streamed.report().staged_bytes));
        KINOMTL_EXPECT(alone != expected, "the video alone differs from the video beside audio");
        TransformerWeights alone_streaming(gpu, kernels, file, config, nullptr,
                                           BlockBind::every_forward, {}, ltx2::AudioWeights::skip);
        Stepper alone_streaming_steps(gpu, kernels, alone_streaming, in, false);
        {
            StreamedBind alone_streamer(gpu, file, alone_streaming);
            KINOMTL_EXPECT(alone_streaming_steps.step(&alone_streamer) == alone &&
                               alone_streaming_steps.step(&alone_streamer) == alone,
                           "the streamed transformer without the audio branch gives the bits of "
                           "the video alone, step after step");
        }

        // Without video: the audio alone over weights without the video branch, as text to audio
        // binds them, through the first forward or streamed through every forward, gives the bits
        // of the audio alone over weights that hold the branch, bound before the step, and stages
        // only the audio stream's own tensors.
        Stepper sound_bound_steps(gpu, kernels, bound, in, true, false);
        const std::vector<std::uint16_t> sound = sound_bound_steps.step(nullptr);
        TransformerWeights sound_later(gpu, kernels, file, config, nullptr, BlockBind::later, {},
                                       ltx2::AudioWeights::bind, ltx2::VideoWeights::skip);
        Stepper sound_streamed_steps(gpu, kernels, sound_later, in, true, false);
        StreamedBind sound_streamed(gpu, file, sound_later);
        KINOMTL_EXPECT(sound_streamed_steps.step(&sound_streamed) == sound && sound_streamed.done(),
                       "the audio alone, binding blocks without the video branch as it runs "
                       "them, gives the bits of the audio alone over every weight bound before");
        std::size_t sound_staged = 0;
        for (int block = 0; block < kSizes.blocks; ++block) {
            runtime::FileStage block_stage(gpu, file, runtime::Residency::activations);
            const std::string block_prefix = config.block_prefix(block);
            block_stage.read([&](const runtime::TensorInfo& t) {
                return std::string_view(t.name).starts_with(block_prefix) &&
                       !ltx2::video_branch(config, t.name);
            });
            sound_staged += block_stage.staged_bytes();
        }
        KINOMTL_EXPECT(
            sound_streamed.report().staged_bytes == sound_staged && sound_staged < video_staged,
            "the bind without the video branch staged " +
                std::to_string(sound_streamed.report().staged_bytes) +
                " bytes, not the audio's own " + std::to_string(sound_staged) +
                ", which is less than the video's " + std::to_string(video_staged));
        TransformerWeights sound_streaming(gpu, kernels, file, config, nullptr,
                                           BlockBind::every_forward, {}, ltx2::AudioWeights::bind,
                                           ltx2::VideoWeights::skip);
        Stepper sound_streaming_steps(gpu, kernels, sound_streaming, in, true, false);
        {
            StreamedBind sound_streamer(gpu, file, sound_streaming);
            KINOMTL_EXPECT(sound_streaming_steps.step(&sound_streamer) == sound &&
                               sound_streaming_steps.step(&sound_streamer) == sound,
                           "the streamed transformer without the video branch gives the bits of "
                           "the audio alone, step after step");
        }

        // FP8: its BF16 outer blocks and F8 inner ones take turns in the one block's storage.
        TransformerWeights f8_streaming(gpu, kernels, f8_file, f8_config, nullptr,
                                        BlockBind::every_forward);
        Stepper f8_streaming_steps(gpu, kernels, f8_streaming, in);
        StreamedBind f8_streamer(gpu, f8_file, f8_streaming);
        KINOMTL_EXPECT(f8_streaming_steps.step(&f8_streamer) == f8_expected &&
                           f8_streaming_steps.step(&f8_streamer) == f8_expected,
                       "an FP8 checkpoint's streamed steps give the bits of its steps over "
                       "weights bound before them");
    });
}
