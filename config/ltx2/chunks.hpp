// A chunked run's options (kinomtl::ltx2::GenerateRequest::Chunks): --chunked or a chunk layout
// option chunks the run, and --no-chunked in a higher layer turns a lower layer's layout off; its
// prompts given as texts or read from files.
#pragma once

#include <optional>

#include "config/admission.hpp"
#include "config/ltx2/options.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// source: chunk_prompt_files read into chunk_prompts, each as prompt_file is read
// (read_prompt_file); refuses both in one layer, a value that is not a list of paths and a file
// that does not read.
void chunk_prompt_files_rule(const Admission& a, text::Value& layer);

// Whether `values` chunk the run: chunked given true, or chunk_frames, chunk_carry_frames or
// chunk_blend_frames given.
bool chunks_run(const text::Value& values);

// A stack rule: a layer that gives chunked = false and none of the layout's options clears the
// layers' below chunk_frames, chunk_carry_frames and chunk_blend_frames, so that the run is one
// pass; a layout given in the same layer still chunks the run, as an effective configuration
// written beside chunked = false gives it. With no layers below known, `below` null, a composed
// configuration replayed or saved, the same for each of them the layer does not give.
void chunk_selection(text::Value& layer, const text::Value* below);

// The run's chunks from the effective values: with chunked true, or chunk_frames,
// chunk_carry_frames or chunk_blend_frames given, its layout, 97 frames carrying 25 unless they
// say otherwise and its blend the carry unless given, its decode, and its prompts, each with
// Unicode's whitespace stripped from both ends; unset otherwise. Throws ConfigError for chunk
// prompts without chunks, or an empty one.
std::optional<kinomtl::ltx2::GenerateRequest::Chunks> chunked_choice(const text::Value& values);

// The exposure a chunked run's stage 2 keeps for each later chunk (--chunk-exposure): keep or off
// as given; auto or unset, keep, but at a stage-2 or decode restart the saved run's, as its run
// log records it (RestartPlan::source_chunk_exposure), whether it ran stage 2 or was a draft, and
// off where it records none, as a run log from before the option, whose run kept none.
kinomtl::ltx2::ChunkExposure chunk_exposure(const text::Value& values, const RestartPlan* restart);

}  // namespace kinomtl::config::ltx2
