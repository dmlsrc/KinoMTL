// Adapter selection and file resolution for the draft and refine. A stage's selected adapter
// becomes an ordinary adapter entry, with its own file, target terms, strengths, and timing.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "config/ltx2/options.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

enum class StageAdapterSource { none, recipe, direct, records, shortcut };

struct StageAdapterChoice {
    const KnownAdapter* adapter = nullptr;
    StageAdapterSource source = StageAdapterSource::none;
    std::string file;  // auto, a size, or a path when a stage option selects an adapter
};

// A named recipe or a direct keyword selects the adapter that stage controls apply to. Explicit
// records target a stage by base strength, before timing. Any explicit choice suppresses the LV
// shortcut for that stage. The distilled model's own adapter belongs to the base recipe.
StageAdapterChoice stage_adapter_choice(const text::Value& values, int stage);

// Whether a stage selects a known adapter, either through stage options or a targeted record.
bool stage_selects_adapter(const text::Value& values, int stage, std::string_view keyword);

// An entry made by a stage option, with its selection source and its ordinary adapter record.
struct StageAdapterRecord {
    std::string source;
    text::Value record;
};

// The stage-option entries selected by `values`, with the draft first when `stage1` and refine
// when `stage2`. A chosen size names the corresponding keyword variant. A chosen path takes the
// known adapter's own target terms. Each entry receives its own stage's strength and timing.
std::vector<StageAdapterRecord> stage_adapter_records(const text::Value& values, bool stage1,
                                                      bool stage2);

// The stage adapters `values` add to a run of `options`, its stages resolved, inserted among its
// adapters right after the distilled entry, else first, in stage_adapter_records' order. Explicit
// adapters keep their relative order.
// A run adds the draft's to the stage 1 it denoises: not a stage-2 restart's or a decode
// restart's; the refiner's to the stage 2 it denoises: not a draft's, a single stage's or a decode
// restart's; and none to a run without video, since they are video adapters. Throws ConfigError
// for a refiner that names an adapter on a run that resolves to one stage, such as LTX-2.5's HDR
// conversion, which has no stage 2 for it; but not for lv-1step, which such a run leaves unused,
// as it does refiner_steps 1.
void add_stage_adapters(GenerateOptions& options, const text::Value& values);

// Whether the run of `options` denoises stage `stage`: stage 1 unless it restarts from stage 2 or
// decode, stage 2 when it runs (stage2_runs).
bool denoises_stage(const GenerateOptions& options, int stage);

// The files of `options`' entries that name a known adapter, each found for its model files
// (find_known_adapter), the size and revision it took recorded in its origin; a draft's or
// refiner's adapter given as a path checked to be a file. An entry no stage the run denoises
// takes, at a decode restart or one in stage 1 alone at a stage-2 restart, is not looked for: its
// path stays empty and its origin is marked unused. With the run's `files`, a warning in
// `warnings`, once for each known adapter, for one off its recipe in a stage the run's own
// transformer denoises (known_adapter_warning); none without them. A warning too for a draft's or
// refiner's adapter given as a path whose file name is a file of another known adapter
// (known_adapter_of_file), which runs with the terms and recipe of the adapter its option names.
// Throws ConfigError for a file that is not found; with `refuse` false, as a dry run and
// --print-config show them, such a file is left empty, which they mark missing.
void resolve_adapter_files(GenerateOptions& options, const kinomtl::ltx2::ModelFiles* files,
                           std::vector<std::string>& warnings, bool refuse = true);

// Check adapter timing against the resolved schedules. A strengths list must match the step
// count in its stage, including a planned refine on a draft run. A list where the entry's base
// strength is 0 yields a warning. A sigma window must cover at least one starting sigma in the
// denoised stages that use it, as kinomtl::ltx2::check_adapter_sigma_windows checks in the sampler.
// Throws kinomtl::Error, or ConfigError for an invalid list length.
void check_adapter_steps(const GenerateOptions& options, std::vector<std::string>& warnings);

// Refuses two entries using the same file at nonzero strength on the same denoising step when
// either is stage-owned or their target filters are the same. Throws ConfigError.
void refuse_stacked_files(const GenerateOptions& options);

// The catalog adapter of a materialized keyword or stage-owned path, if any.
const KnownAdapter* known_adapter_entry(const GenerateOptions& options, std::size_t index);

// The warning for an HDR run with an adapter selected by a stage option.
std::optional<std::string> hdr_stage_adapters_warning(const GenerateOptions& options);

// How a run names its adapter entry `index`: "adapters[K]", K its place among the configuration's
// adapters, as --set adapters[K] names it; the option that added it, for an entry the draft's or
// the refiner's options add ("draft_steps 2", "draft sol25-adapter", "refiner_steps 1",
// "refiner sol25-adapter"); "the HDR IC-LoRA" for the entry an HDR conversion adds after the rest
// (found_hdr_adapter).
std::string entry_label(const GenerateOptions& options, std::size_t index);

// entry_label with what the entry is, as the plan, --print-config and messages show it: the
// keyword and size it was found by ("adapters[1] (evoworld)", "draft sol25-adapter (sol25 4gb)",
// "draft_steps 2 (lv-2step)"), or that it is the distilled adapter ("adapters[0] (the distilled
// adapter)").
std::string entry_text(const GenerateOptions& options, std::size_t index);

// The run log's adapter_sources in application order. Each entry records its label, source
// option, keyword, size, file, cached revision, and target terms. For each stage it keeps the
// entry's base strength, window, and authored list, alongside its evaluated step strengths
// (null for a stage the run skips).
text::Value adapter_sources(const GenerateOptions& options);

}  // namespace kinomtl::config::ltx2
