// LTX-2's restart stage locks compare each completed stage's options, including its selected
// adapters and their authored timing, and name the changed options in the refusal.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/model.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// Each field the restart's stage locks whose value differs between this invocation and the saved
// run, refused by path in its policy's words; a draft's stop after stage 1, which a restart starts
// after; and a list of seeds, since a restart runs one.
void refuse_restart_changes(const Model& model, const text::Value& current,
                            const text::Value& parent, std::string_view stage);

// What a stage-2 restart changes in stage 2 from the saved run, `except` aside: each field a decode
// restart locks, since it keeps both stages, and generate_audio, which a decode restart leaves open
// but which sets whether stage 2 runs the audio beside the video, whose value differs between this
// invocation and the saved run as that lock compares it, by path in the fields' order. A stage-2
// restart's own locks have refused a change to stage 1's, so what differs is stage 2's: its refiner
// and schedule, its options and its share of the images, its audio, the adapters and temporal
// coherence.
std::vector<std::string> stage2_changes(const Model& model, const text::Value& current,
                                        const text::Value& parent,
                                        std::span<const std::string_view> except);

// What a stage-2 restart draws stage 2's noise with otherwise than the saved run: the seed and the
// noise stream, which no restart locks, whose values differ between this invocation and the saved
// run, by path in that order.
std::vector<std::string> stage2_noise_changes(const Model& model, const text::Value& current,
                                              const text::Value& parent);

}  // namespace kinomtl::config::ltx2
