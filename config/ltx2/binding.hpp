// LTX-2's binding, its command's: the effective values read into the run's options (options.hpp),
// with the seed, the frame rate and the images as their fields hold them, and a restart's plan.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "config/generate_config.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/options.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// A frame rate, exact: KinoMTL times its frames by a rational rate, which a decimal of up to 18
// digits or a fraction gives; a float whose shortest spelling has an exponent (from 1e16, or below
// 1e-4), such as 1e+300, has none.
FrameRate rate_of(const text::Value& value);

// The image records, each path with its leading ~ expanded, whichever layer gave it.
std::vector<ImageCondition> images_of(const text::Value& value);

// The authored records, followed by the legacy local-0 guide when given.
std::vector<ImageCondition> configured_images(const text::Value& values);

GenerateOptions read_options(const text::Value& values);

// Whether `values` make a text-to-audio run: generate_video given false.
bool text_to_audio(const text::Value& values);

// The denoising stages `values` run: those given, else 1 for text to audio or frozen video, else
// kinomtl::ltx2::default_stages for the generation they name, an HDR conversion's when hdr and
// hdr_reference are given; none when that conversion's default needs the generation the model files
// hold, model_generation unset.
std::optional<std::int64_t> resolved_stages(const text::Value& values);

// A composed configuration's options: its effective values read, and a restart's plan from the
// saved run LTX-2's restart read (restart.hpp). Throws kinomtl::Error for a value the options
// refuse, and for a saved run another model read.
GenerateOptions bind_options(const GenerateConfiguration& configuration);

}  // namespace kinomtl::config::ltx2
