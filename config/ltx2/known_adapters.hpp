// The adapters KinoMTL knows by keyword (adapters.json, embedded at build time): each one's Hugging
// Face repository and the files that hold it, by size where it comes in several; the generation
// and the model it was made for; the target terms and stage strengths an entry naming it takes
// unless it gives its own; and the value --draft or --refiner names it by, for an adapter that
// runs a draft or a refine, with the level a refine by it starts from at --refiner-noise auto.
// Adding an adapter is an entry in that file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::config::ltx2 {

// The model a known adapter was made for beside its generation: the distilled model (the distilled
// transformer, or the dev one with Lightricks' distilled adapter), the dev transformer (with or
// without the distilled adapter), or the dev transformer with the distilled adapter; any where it
// does not matter.
enum class AdapterBase : std::uint8_t { any, distilled, dev, dev_distilled };

// One size of a known adapter: its label, as a keyword's suffix names it ("4gb"), empty for an
// adapter of one size; and the files that hold it, paths in its repository, the first preferred and
// each after it the same tensors under other names (a ComfyUI copy).
struct AdapterSize {
    std::string label;
    std::vector<std::string> files;
};

struct KnownAdapter {
    std::string keyword;  // "sol25"
    std::string title;    // what it is, in messages: "the SoL refiner adapter for LTX-2.5"
    std::string repo;     // "dmlsrc/LTX-2.5-Distilled-SoL-Refiner-LoRA"
    // Its sizes, largest first; one, unlabeled, for an adapter that comes in one size.
    std::vector<AdapterSize> sizes;
    kinomtl::ltx2::ModelGeneration generation = kinomtl::ltx2::ModelGeneration::ltx25;
    AdapterBase base = AdapterBase::any;
    // What an entry naming it takes unless it gives its own: its target terms, and its strength in
    // each stage, a stage's own replacing the common strength there as an entry's does.
    std::vector<std::string> exclude;
    std::vector<std::string> include;
    std::optional<double> stage1_strength;
    std::optional<double> stage2_strength;
    // The value --draft names it by ("sol25-adapter", "lv-2step"), and the value --refiner names
    // it by ("sol25-adapter", "lv-1step"), each empty for an adapter that does not run that stage;
    // and the noise level --refiner-noise auto starts a refine by it from, a ladder name.
    std::string draft;
    std::string refiner;
    std::string refiner_noise;
};

// The known adapters a data file `json` lists, in its order, read as known_adapters reads the
// built-in one; `where` names the file in messages. Throws kinomtl::Error naming the entry: a
// missing or unknown key, a keyword that is not lowercase letters, digits and dashes or is given
// twice, a size label that a keyword would not spell, no file, a generation other than "2.3" or
// "2.5", an unknown base, a target term that is not one, a strength that is not finite, a draft or
// refiner value that is a built-in one or another adapter's, a refiner without its noise level,
// and a noise level that is not a ladder name.
std::vector<KnownAdapter> read_known_adapters(std::string_view json, std::string_view where);

// Every known adapter, in the built-in file's order. The file is read once; a file that does not
// read is a build's error, and throws as read_known_adapters does.
std::span<const KnownAdapter> known_adapters();

// What a keyword names: a known adapter, and the size it asks for, empty for the adapter's
// keyword alone, which takes the largest size found.
struct KnownChoice {
    const KnownAdapter* adapter = nullptr;
    std::string size;
};

// The adapter and size `keyword` names: an adapter's keyword ("sol25"), or KEYWORD-SIZE for one of
// its sizes ("sol25-4gb"); none for any other text.
std::optional<KnownChoice> known_choice(std::string_view keyword);

// Whether --adapter reads `token` as a keyword: one known_choice takes, with no / and no . in it.
// Any other token is a path, so ./NAME names a file called like a keyword.
bool is_known_keyword(std::string_view token);

// Every keyword known_choice takes, sorted, for a refusal's suggestions.
std::vector<std::string> known_keywords();

// The adapter --draft names by `value` ("sol25-adapter", "lv-2step"); null for any other value.
const KnownAdapter* known_draft_adapter(std::string_view value);

// The adapter --refiner names by `value` ("sol25-adapter", "lv-1step"); null for any other value.
const KnownAdapter* known_refiner_adapter(std::string_view value);

// The known adapter `path` is a file of by its file name, one of its sizes' files or their
// copies; a PEFT export's adapter_model.safetensors, the name of every such export, only at its
// path in the repository, as find_known_adapter looks for it. Null for any other file.
const KnownAdapter* known_adapter_of_file(const std::filesystem::path& path);

// A known adapter's file as found for a run (find_known_adapter): its path, as found; the size it
// is, empty for an adapter of one size; and the cached snapshot's revision when it came from there.
struct FoundAdapter {
    std::filesystem::path path;
    std::string size;
    std::string revision;
};

// The file of `choice` for a run of `request`'s model files: its size when it names one, else each
// size in turn, the largest first, the first found winning; each size's files looked for beside
// the named model files, then in the repository's cached main snapshot
// (kinomtl::ltx2::find_repository_file). Throws ConfigError when it is not found, saying where it
// was looked for, with the `hf download REPO FILE` command of the size asked for, the largest when
// none is; `asked` names what asked for it in that message ("--adapter sol25").
FoundAdapter find_known_adapter(const KnownChoice& choice,
                                const kinomtl::ltx2::ModelFileRequest& request,
                                std::string_view asked);

// How to get `choice`'s file: "download it: `hf download REPO FILE` (or by hand from
// https://huggingface.co/REPO)", the file of the size it names, else the largest.
std::string known_download_hint(const KnownChoice& choice);

// The warning for a known adapter off its recipe on a run of `files`, `distilled` whether the run
// takes Lightricks' distilled adapter: a run of another generation than its own, or a transformer
// that is not its base (kinomtl::ltx2::ModelFiles::transformer_kind); none on its recipe, for an
// adapter of any base on its generation, and for a transformer that is neither the dev nor the
// distilled file, whose kind its file does not say.
std::optional<std::string> known_adapter_warning(const KnownAdapter& adapter, bool distilled,
                                                 const kinomtl::ltx2::ModelFiles& files);

}  // namespace kinomtl::config::ltx2
