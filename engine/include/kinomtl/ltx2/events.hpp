// What an LTX run reports as it goes: each phase's start, its progress, each denoising step, and
// its end with its time and results, in the order they happen. A front end turns them into its
// lines or views; configuration keeps a run log's timings from them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "kinomtl/ltx2/report.hpp"

namespace kinomtl::ltx2 {

// The parts of a run, in the order a whole run takes them.
enum class Phase {
    load_latents,       // a restart's latents station read
    encode_prompt,      // the prompt encoded
    predict_duration,   // an automatic duration's frames, from the duration head
    save_text,          // the prompt's encoding written as a text station
    load_text,          // a text station's prompt tensors read
    encode_images,      // a stage's image conditions encoded
    encode_reference,   // an HDR conversion's reference video decoded and encoded for a stage
    save_conditioning,  // a stage's media-conditioning sidecar written
    load_transformer,   // the transformer's global weights bound
    denoise,            // a stage's denoising steps
    save_latents,       // latents written as a station, a restart's read ones among them
    upscale,            // the video latent upscaled for stage 2
    restyle_latent,     // the upscaled latent restyled to the stage-1 latent (AdaIN)
    read_gauge,         // the final latent read on the overdrive gauge, for AdaIN's guard
    decode_audio,       // the audio decoded and vocoded
    decode_video,       // the video decoded, and encoded when the run writes an MP4
    encode_video,       // a frozen video file's frames decoded and encoded by the video VAE
    mux_video,          // a frozen video file's own video track written with the new audio
    encode_audio,       // a frozen audio file's sound read and encoded by the audio VAE
};

struct GenerateEvent {
    enum class Kind {
        started,   // the phase begins
        advanced,  // the phase moved on by `units`: an image encoded, a batch of frames decoded
        step,      // a denoising step ended
        ended,     // the phase ended
        adapter,   // one source's placement for the stage about to run
        warning,   // something the run goes on past, in `message`
    };
    Kind kind = Kind::started;
    Phase phase = Phase::load_latents;
    // The phase as the run log and the console name it: "LTX-2: distilled stage 1".
    std::string_view name;
    int stage = 0;  // a stage's phase's stage, 1 or 2; 0 for the others
    // started and step: the units the phase counts, and their name ("step", "frame" or
    // "image"), when it counts them.
    std::optional<std::int64_t> total;
    std::string_view unit;
    double units = 0.0;     // advanced
    std::int64_t step = 0;  // step: the step that ended, from 0
    StepTiming timing;      // step: its times
    // ended: the phase's time by the run's clock and the units it did; a video decode's tiles;
    // a prompt encoding's report, a duration prediction's, or a restyle's or a gauge reading's
    // AdaIN report, valid during the call.
    double seconds = 0.0;
    std::int64_t count = 0;
    std::size_t tiles = 0;
    const PromptReport* prompt = nullptr;
    const DurationReport* duration = nullptr;
    const AdainReport* adain = nullptr;
    const AdapterReceipt* adapter = nullptr;  // valid during the call
    std::string_view message;                 // warning: valid during the call
};

}  // namespace kinomtl::ltx2
