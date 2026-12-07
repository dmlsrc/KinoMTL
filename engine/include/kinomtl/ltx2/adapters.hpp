// LTX's ordered adapter selections and their independent stage strengths.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kinomtl/ltx2/sigma_window.hpp"

namespace kinomtl::ltx2 {

// An entry's targets: those an include term matches, or all of them when it has none, less those
// an exclude term matches. Each term is a string AdapterTerm parses.
struct AdapterSelection {
    std::filesystem::path path;
    double strength = 1.0;
    std::vector<std::string> exclude;
    std::vector<std::string> include;
    std::optional<double> stage1_strength;
    std::optional<double> stage2_strength;
    // The noise levels the entry applies at, its bands in order, each band's value a strength
    // (sigma_window.hpp); empty for every level. A stage's own window, when given, replaces it in
    // that stage.
    std::vector<SigmaBand> sigma_window;
    std::vector<SigmaBand> stage1_sigma_window;
    std::vector<SigmaBand> stage2_sigma_window;
    // The entry's strength at each step of a stage, in its schedule's order, the first for the step
    // that starts at its highest level; empty when not given. A stage's list replaces the common
    // window there, as its own window would; a stage takes a list or a window of its own, not both.
    std::vector<double> stage1_steps;
    std::vector<double> stage2_steps;

    // An explicit stage value replaces the common strength, including zero and negative values.
    double strength_for_stage(int stage) const;
    // The stage's window: its own when given, else the common one; empty for every level, and for
    // a stage that gives a list of strengths, which replaces it.
    const std::vector<SigmaBand>& window_for_stage(int stage) const;
    // The stage's list of strengths, one a step; empty when it gives none.
    const std::vector<double>& steps_for_stage(int stage) const;
    // Whether the entry's strength can change from step to step in the stage: it gives the stage a
    // list or a window applies there.
    bool by_step(int stage) const;
    // The entry's strength at each step of `sigmas`, a stage's schedule. At stage strength 0, 0 at
    // every step: the entry is off in the stage, whatever its window or list. Otherwise, with a
    // list, the list itself; without a window, the stage's strength at every step; with one, a
    // step takes the first band that holds the level it starts from, at the band's strength or
    // else the stage's, and runs without the entry when no band holds that level. Levels compare
    // at FP32, as the schedule runs, so that a band edge written as one of the schedule's levels
    // holds it. Throws kinomtl::Error for a list that is not one finite strength a step of
    // `sigmas`, or beside a window of the stage's own.
    std::vector<double> step_strengths(int stage, std::span<const float> sigmas) const;
};

struct StageAdapter {
    std::filesystem::path path;
    double strength = 1.0;
    std::vector<std::string> exclude;
    std::vector<std::string> include;
    // In a stage's profile, the strength at each of the stage's steps of an entry whose strength
    // goes by step there, by a sigma window or a list; empty in a step's own profile and for any
    // other entry.
    std::vector<double> step_strengths;
    bool operator==(const StageAdapter&) const = default;
};

// LTX-2.3's and LTX-2.5's transformer blocks, numbered 0 to 47.
inline constexpr std::int64_t kAdapterBlocks = 48;

// One include or exclude term: the targets that carry every named category, and, when it names
// blocks, sit in one of them. `attn1.gate` is the self-attention gates, `attn1@0-7+40-47` the
// self-attention of blocks 0 to 7 and 40 to 47, and `@0-23` every target of blocks 0 to 23.
struct AdapterTerm {
    std::vector<std::string> categories;                        // ascending, distinct
    std::vector<std::pair<std::int64_t, std::int64_t>> blocks;  // merged inclusive ranges

    bool matches(const std::set<std::string>& target_categories,
                 std::optional<std::int64_t> block) const;
};

// A term's parts: category names joined by dots, then optionally @ and block numbers or ranges
// joined by +. Refuses an empty term or name, an unknown category, and a block outside 0 to 47
// or a range that runs backwards.
AdapterTerm parse_adapter_term(std::string_view text);
// The term in one spelling: its categories in order, its blocks merged, `attn1.gate@0-7+40-47`.
std::string canonical_adapter_term(std::string_view text);

// A source's structural placement at one stage. File identity and configuration describe the
// bytes inspected before fusion; identity is observational, never a cross-generation veto.
struct AdapterReceipt {
    int stage = 0;
    std::filesystem::path path;
    double strength = 1.0;
    std::vector<std::string> exclude;
    std::vector<std::string> include;
    std::uint64_t file_size = 0;
    std::int64_t modified_ns = 0;
    std::string configuration_source;
    std::string configuration_json;
    std::vector<double> intrinsic_scales;
    std::optional<std::string> declared_generation;
    std::optional<bool> generation_mismatch;
    std::size_t complete_targets = 0, placed_targets = 0, selected_targets = 0;
    std::size_t bare_parameter_targets = 0;
    std::size_t bias_targets = 0, difference_targets = 0;  // placed B biases and differences
    // Of those, the updates to feed-forward biases the transformer lacks, which start at zero.
    std::size_t added_biases = 0;
    std::size_t training_only_tensors = 0;
    double structural_coverage = 0.0;
    bool effective = false;
    std::map<std::string, std::size_t> target_categories, skipped_reasons;
    std::map<std::int64_t, std::size_t> target_blocks;  // targets the terms keep, per block
    // The strength at each of the stage's steps of an entry whose strength goes by step there, by a
    // sigma window or a list; empty for any other.
    std::vector<double> step_strengths;
    std::vector<std::string> warnings;
};

// Author order, with zero-strength entries removed before opening any adapter files. Repeated
// paths remain separate entries. No filesystem access, generation or coverage restriction.
std::vector<StageAdapter> adapter_profile_for_stage(std::span<const AdapterSelection> selections,
                                                    int stage);
// The stage's profile over its schedule `sigmas`: the entries that apply at one of its steps or
// more, each at its stage strength, an entry whose strength goes by step in the stage, by a window
// or a list, with its strength at every step.
std::vector<StageAdapter> adapter_profile_for_stage(std::span<const AdapterSelection> selections,
                                                    int stage, std::span<const float> sigmas);

// Consecutive steps of a stage that run with one profile, from step `first` up to `end`, which
// they do not include. A step's profile holds the entries that apply at that step, each at its
// strength there.
struct AdapterSegment {
    std::size_t first = 0, end = 0;
    std::vector<StageAdapter> profile;
};
// A stage's steps grouped by the profile each runs with: one segment for a stage whose entries
// have no windows, more where a window starts, stops or changes an entry from one step to the
// next.
std::vector<AdapterSegment> adapter_segments(std::span<const AdapterSelection> selections,
                                             int stage, std::span<const float> sigmas);

// Refuses an entry's window, its common one or a stage's own, that holds no starting level of a
// step it would select: of `stage1` or `stage2`, the schedules of the stages a run denoises
// (empty for a stage it does not run), in those where the entry's strength is not 0 and the
// window is the stage's. Its bands were written for other schedules.
void check_adapter_sigma_windows(std::span<const AdapterSelection> selections,
                                 std::span<const float> stage1, std::span<const float> stage2);

// Refuses an entry's list of strengths for a stage a run denoises, `stage1` or `stage2` its
// schedule (empty for a stage it does not run), where the entry's strength is not 0: a list beside
// a window of the stage's own, a strength that is not finite, and a list whose count is not the
// stage's steps, naming the stage, its steps and the levels they start from.
void check_adapter_step_lists(std::span<const AdapterSelection> selections,
                              std::span<const float> stage1, std::span<const float> stage2);

// Reads the header of an adapter active in a stage with an SDR reference video. A declared
// reference_downscale_factor must be 1 for the full-resolution guide.
void check_reference_video_adapter(const std::filesystem::path& path, int stage);

// The category names a term can use.
std::span<const std::string_view> adapter_target_categories() noexcept;
// Refuses a list holding a term parse_adapter_term refuses.
void check_adapter_terms(std::span<const std::string> terms);

}  // namespace kinomtl::ltx2
