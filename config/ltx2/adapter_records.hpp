// The ordered adapter records of LTX's command line, with sparse member presence preserved.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/admission.hpp"
#include "config/model.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// --adapter PATH starts a record; PATH.safetensors:S or :S1:S2 adds strengths. One sets the common
// strength, two set only stage strengths. --adapter KEYWORD, KEYWORD:S or KEYWORD:S1:S2 starts a
// record that names a known adapter (known_adapters.hpp) by its keyword, its `name` member, where a
// token is a keyword when it is a known one with no / and no . in it, so ./NAME names a file. Each
// modifier sets a member of the latest record, once. --adapter-distilled marks an entry
// Lightricks' distilled adapter, which needs no path: with no record before it, or after a
// path-less distilled entry, --adapter-distilled true starts an entry of its own; after
// --adapter PATH it marks that file, and after --adapter KEYWORD it is refused, since a known
// adapter is not the distilled one. Paths are literal when the .safetensors: suffix is nonnumeric.
// No file is opened to decide the grammar. With no --adapter, the records edit those of the layers
// below instead of replacing them: the distilled entry's members set over their distilled entry,
// or the entry added first; with no entry to mark, --adapter-distilled false, or
// --no-adapter-distilled, drops their distilled entry.
std::unique_ptr<RecordReader> adapter_record_reader();

void admit_adapter_member(const Admission& a, std::string_view name, const text::Value& value,
                          const std::string& where);

// A layer rule: each adapter record's windows, its common one and each stage's own, in the one
// spelling KinoMTL prints and records them in, high to low (kinomtl::ltx2::sigma_window_text), so
// that a record given 0:0.909375 holds 0.909375:0; a window the band grammar refuses stays as
// given, for its refusal to quote.
void adapter_window_spelling(text::Value& layer);

// A record's selection, its path expanded through the shared user-path policy; a distilled record
// may have none, which apply_distilled gives it, and a record that names a known adapter by
// keyword has none until its file is found (resolve_adapter_files), and takes the adapter's target
// terms and stage strengths for each of those members it does not give. Unset stage strengths
// remain unset. Throws for a record with neither a path, a keyword nor the distilled marker, for
// one with a path and a keyword, and for one with a keyword marked distilled.
kinomtl::ltx2::AdapterSelection adapter_selection(const text::Value& record);

// Target terms as a set, with equivalent spellings collapsed.
std::vector<std::string> canonical_adapter_terms(std::span<const std::string> terms);

// Whether a record is marked distilled.
bool is_distilled(const text::Value& record);

// The keyword a record names its adapter by; empty for one that names none.
std::string keyword_of(const text::Value& record);

// The authored base strength in one stage, including the known adapter's defaults. This can
// inspect sparse layers without materializing the record's timing or targets.
double adapter_record_strength(const text::Value& record, int stage);

// The record marked distilled: its place among the selections, and whether it set a common
// strength, which then holds in each stage it set no strength for.
struct DistilledEntry {
    std::size_t index = 0;
    bool strength_given = false;
};

// The distilled entry given the model files' adapter, named or found, and, unless it set a common
// strength, the generation's distilled strength in each stage it left unset. Throws ConfigError
// for another entry with the same file, whose strengths belong on the distilled entry.
void apply_distilled(std::vector<kinomtl::ltx2::AdapterSelection>& adapters,
                     const DistilledEntry& entry, const kinomtl::ltx2::ModelFiles& files);

}  // namespace kinomtl::config::ltx2
