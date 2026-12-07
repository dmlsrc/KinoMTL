// Text to audio, generate_video off: the audio alone, in one stage on stage 1's schedule and
// sampler. What only a run with video, or its stage 2, takes is refused beside it.
#pragma once

#include "config/generate_config.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// Refuses an exact output that is not the run's own file: an .mp4 for a run with video, an .m4a
// for text to audio. Then, with generate_video given false, refuses what asks for something it
// lacks; an option at its default does nothing, and the records of a run write defaults out, so
// those stay accepted. generate_audio false, which leaves nothing to generate; what conditions or
// decodes video frames: images, first_frame_mode guide, first_frame_marker always, generated
// keyframes above 0, hdr, hdr_reference, reference_video, save_vae_frames and save_frames on;
// what runs or shapes a stage 2 or a draft: a refiner other than distilled, refiner_steps 1,
// stage2_sigmas of any level,
// a stage2_sampler or a refiner_audio other than auto, stage 2's sparse steps, adain or any of its
// sub-options given at any value, stages 2 and stop_after stage-1; a draft that names an adapter, a
// video adapter; and stage 1's sparse steps, which make video attention sparse. Throws ConfigError
// naming the option. The options that only shape the video, its size and its decoder among them,
// and the refiner's path, text and noise, which a distilled refiner takes none of, stay accepted
// and have no effect; draft_steps sets the audio stage's schedule, its two-step adapter, a video
// adapter, left out.
void check_text_to_audio(const Model& model, const text::Value& values);

}  // namespace kinomtl::config::ltx2
