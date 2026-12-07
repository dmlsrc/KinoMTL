// Temporal coherence as the configuration takes it (kinomtl/ltx2/coherence.hpp): draft_coherence
// and refiner_coherence, each stage's strength, tau; draft_coherence_sigma_window and
// refiner_coherence_sigma_window, the noise levels each stage takes it at, in the adapters' band
// grammar (kinomtl/ltx2/sigma_window.hpp); coherence_frames, the window of latent frames it
// measures within; and coherence_conditions, the conditioning tokens' treatment. What they refuse,
// how a layer that turns a stage's off clears what only it read, the engine's request, how a
// restart compares them, and what the plan, the printed configuration and the run log show.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/ltx2/options.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// The coherence options, in their declaration order.
inline constexpr std::string_view kCoherenceOptions[] = {"draft_coherence"_option,
                                                         "refiner_coherence"_option,
                                                         "draft_coherence_sigma_window"_option,
                                                         "refiner_coherence_sigma_window"_option,
                                                         "coherence_frames"_option,
                                                         "coherence_conditions"_option};

// The coherence `values` give, as the engine takes it: each stage's strength, 0 unless given, and
// its window's bands, none unless given; the window's frames, 9 unless given and 0 for all; the
// conditions, scale unless given. Throws ConfigError, naming the option, for a window the band
// grammar refuses.
kinomtl::ltx2::CoherenceRequest coherence_request(const text::Value& values);

// The first coherence option `values` give that asks for something: a strength above 0, or any of
// the others; empty for none, a strength of 0 asking for nothing.
std::string_view asking_coherence_option(const text::Value& values);

// The refusals, once the layers are merged: a window the band grammar refuses, or beside its
// stage's strength 0, where it would do nothing; a window that holds no level a step of its stage's
// schedule starts from; coherence_frames and coherence_conditions beside both strengths 0; the
// refine's strength above 0, or its window, beside one stage (stages 1), which has no refine, its
// strength of 0 asking for nothing; a strength above 0 on a clip of one
// latent frame (frames 1), which has no other frame to attend to; a step's tau, from its stage's
// strength or a band's, past FP32's range (kinomtl::ltx2::coherence_tau_fits); and any of them that
// asks for something (asking_coherence_option) beside a frozen video or at an audio restart, which
// hold their video as it is. Text to audio's refusal is its own (check_text_to_audio). Throws
// ConfigError.
void check_coherence(const text::Value& values);

// A layer rule: draft_coherence_sigma_window and refiner_coherence_sigma_window in the one spelling
// KinoMTL prints and records a window in, high to low (kinomtl::ltx2::sigma_window_text), so that
// 0:0.99 reads back as 0.99:0; a window the band grammar refuses stays as given, for its refusal
// to quote.
void coherence_window_spelling(text::Value& layer);

// A stack rule: a layer that gives draft_coherence or refiner_coherence 0 clears the layers' below
// window of that stage, which only its strength reads, and, when both strengths are then 0,
// coherence_frames and coherence_conditions. With no layers below known, `below` null, a composed
// configuration replayed or saved, the same for those of its own it does not give. A layer that
// gives a strength above 0 clears nothing, so a restart that restates it keeps the saved window.
void coherence_selection(text::Value& layer, const text::Value* below);

// A coherence field as a restart's lock compares it at `stage` ("stage-2" or "decode"), by its
// effect on the stages the restart keeps: a window by its bands' values (sigma_window_value) while
// its stage takes the gain, a step's tau above 0, else null; coherence_frames and
// coherence_conditions as they resolve for each kept stage that takes the gain, else null (a
// stage-2 restart keeps stage 1, a decode both); nullopt for any other field, the strengths among
// them, which compare as numbers.
std::optional<text::Value> coherence_stage_value(const text::Value& values, std::string_view path,
                                                 std::string_view stage);

// What a stage's strength or window gives its steps, which a restart's lock compares beside its
// value, so that a change of either that gives each step the same tau is no change: the stage's
// tau at each step of its schedule, null when none is above 0, the stage then without the gain as
// at strength 0; nullopt for any other field, and for a window the band grammar refuses.
std::optional<text::Value> coherence_effect(const text::Value& values, std::string_view path);

// Stage `stage`'s schedule as `options` run it, at FP32: its own, else the distilled one.
std::vector<float> stage_schedule(const GenerateOptions& options, int stage);

// A stage's coherence as the plan, the printed configuration and the console show it: "tau 4 on
// steps 2 to 4 of 4 (sigma window 0:0.99), 9-frame windows, conditions scaled", the steps one by
// one when they differ, or "off" when no step of `sigmas` takes it.
std::string coherence_stage_text(const kinomtl::ltx2::CoherenceRequest& request, int stage,
                                 std::span<const float> sigmas);

// The run log's coherence at the start of a run with video: the options as they resolve, and for
// each stage the run denoises its strength, its window's bands and each step's tau over its
// schedule.
text::Value coherence_record(const GenerateOptions& options);

}  // namespace kinomtl::config::ltx2
