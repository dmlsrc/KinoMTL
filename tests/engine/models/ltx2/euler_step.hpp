// One Euler step of a small LTX transformer, from the same latents and contexts every time: what
// the bind tests compare, bit for bit, across ways of binding the same weights.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/denoise.hpp"
#include "engine/models/ltx2/latents.hpp"
#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/engine/models/ltx2/ltx_checkpoint.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace kinomtl::test {

inline constexpr ltx2::VideoLatentShape kStepVideo{3, 2, 2};
inline constexpr std::int64_t kStepAudioTokens = 5, kStepContext = 9;

// What every step starts from, for a transformer of sizes `s`: the latents, written back before
// each step, and the contexts.
struct StepInputs {
    LtxSizes sizes;
    std::vector<_Float16> video_start;
    std::vector<_Float16> audio_start;
    std::vector<float> video_positions = ltx2::video_positions(kStepVideo, 24.0);
    std::vector<float> audio_positions = ltx2::audio_positions(kStepAudioTokens);
    runtime::Buffer video, audio, video_context, audio_context;

    StepInputs(runtime::Gpu& gpu, const LtxSizes& s)
        : sizes(s),
          video_start(
              normal_f16(static_cast<std::size_t>(kStepVideo.tokens() * s.latent), 0, 1, 11)),
          audio_start(normal_f16(static_cast<std::size_t>(kStepAudioTokens * s.latent), 0, 1, 12)),
          video(upload(gpu, video_start, "video latent")),
          audio(upload(gpu, audio_start, "audio latent")),
          video_context(
              upload(gpu, normal_f16(static_cast<std::size_t>(kStepContext * s.video), 0, 1, 13),
                     "video context")),
          audio_context(
              upload(gpu, normal_f16(static_cast<std::size_t>(kStepContext * s.audio), 0, 1, 14),
                     "audio context")) {}
};

// Euler steps over one transformer's weights, each from the inputs' latents; without `audio`, of
// the video alone, and without `video`, of the audio alone.
class EulerStepper {
   public:
    EulerStepper(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                 const ltx2::TransformerWeights& weights, StepInputs& in, bool audio = true,
                 bool video = true)
        : in_(in),
          video_tokens_(video ? kStepVideo.tokens() : 0),
          audio_tokens_(audio ? kStepAudioTokens : 0),
          transformer_(gpu, kernels, weights,
                       ltx2::TransformerShape{video_tokens_, audio_tokens_,
                                              video ? kStepContext : 0, audio ? kStepContext : 0}),
          denoiser_(gpu, transformer_, video_tokens_, audio_tokens_, in.sizes.latent) {}

    // The step from 0.725 to 0.421875 with `hook` on its forward: the latents' bits after it,
    // video then audio, of the streams it runs.
    std::vector<std::uint16_t> step(ltx2::BlockHook* hook) {
        const bool video = video_tokens_ > 0;
        const bool audio = audio_tokens_ > 0;
        const LtxSizes& s = in_.sizes;
        in_.video.bytes().copy_from(
            std::as_bytes(std::span(in_.video_start)).first(in_.video.size()));
        in_.audio.bytes().copy_from(
            std::as_bytes(std::span(in_.audio_start)).first(in_.audio.size()));
        const ltx2::DenoiseStreams streams{
            video ? runtime::view(in_.video, runtime::DType::f16, {kStepVideo.tokens(), s.latent})
                  : runtime::TensorView{},
            audio ? runtime::view(in_.audio, runtime::DType::f16, {kStepAudioTokens, s.latent})
                  : runtime::TensorView{},
            video ? std::span<const float>(in_.video_positions) : std::span<const float>(),
            audio ? std::span<const float>(in_.audio_positions) : std::span<const float>(),
            video ? runtime::view(in_.video_context, runtime::DType::f16, {kStepContext, s.video})
                  : runtime::TensorView{},
            audio ? runtime::view(in_.audio_context, runtime::DType::f16, {kStepContext, s.audio})
                  : runtime::TensorView{}};
        denoiser_.begin_stage(streams);
        denoiser_.step(streams, Sampler::euler, 0.725f, 0.421875f, nullptr, hook);
        std::vector<std::uint16_t> bits;
        if (video) {
            bits = snapshot<std::uint16_t>(in_.video);
        }
        if (audio) {
            const std::vector<std::uint16_t> audio_bits = snapshot<std::uint16_t>(in_.audio);
            bits.insert(bits.end(), audio_bits.begin(), audio_bits.end());
        }
        return bits;
    }

   private:
    StepInputs& in_;
    std::int64_t video_tokens_;
    std::int64_t audio_tokens_;
    ltx2::Transformer transformer_;
    ltx2::Denoiser denoiser_;
};

}  // namespace kinomtl::test
