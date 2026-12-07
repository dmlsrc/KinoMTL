// A model as composition takes it. Its parts (ModelConfiguration): its options file, which declares
// its own options beside the shared ones, and what data cannot state, kept with the model. The
// checks its fields add to their types, with their messages, and the value grammar each takes; how
// the command line gives its record collections; its layer rules in their phases, the shared ones
// it runs among its own; its record rules; the work its dry run refuses; and its restarts: the
// prepared saved run read and the fields each stage locks. Binding the
// values into a run's options is the model's command's, not composition's. The model (Model): those
// parts, with its schema read from their files, checked against the code and indexed. The catalog
// (config/models.cpp) holds each model by its name.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/admission.hpp"
#include "config/field.hpp"
#include "config/grammars.hpp"
#include "config/schema_reader.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

class Model;
struct SavedRun;

// A layer rule, run on one layer in its phase: a source rule reads files, its messages placed by
// the layer's admission; the others are pure.
using SourceRule = void (*)(const Admission& a, text::Value& layer);
using LayerRule = void (*)(text::Value& layer);
// A layer rule that reads the layers below it, merged, to tell a choice that changes their value
// from one that names it again; null `below` where no layers are known, a composed configuration
// replayed or saved, which the rule takes as a change.
using StackRule = void (*)(text::Value& layer, const text::Value* below);
// A rule on the merged values: the effective values', or the printed configuration's.
using ValuesRule = void (*)(text::Value& values);

// A record collection's command line, as the model reads it (the item flag's shorthand the model's
// own): in the command line's order, the item flag starts a record, and each member flag sets one
// member of the latest.
class RecordReader {
   public:
    virtual ~RecordReader() = default;
    // One flag and its value. Throws kinomtl::Error, its message prefixed with the flag as
    // "FLAG: message".
    virtual void read(std::string_view flag, std::string_view value) = 0;
    // The records as the field's value: an array of tables, each with the members given.
    virtual text::Value value() const = 0;
    // Whether the command line edits the records the layers below it give, which edit() then
    // returns, instead of replacing them with value(), as a list in a higher layer does.
    virtual bool edits() const { return false; }
    // The records from the layers below, merged; null when none gives them.
    virtual text::Value edit(const text::Value* /*below*/) const { return value(); }
};

// A model's parts. Its files are required; any other part may be absent, a model with no grammar,
// no field checks, no records, no rules, no dry run or no restarts.
struct ModelConfiguration {
    SchemaFiles (*files)();
    // The checks a field adds to its type's, after them.
    void (*check_value)(const Admission& a, const GenerateField& field, const std::string& where,
                        const text::Value& value);
    // The value grammar a field takes, if any.
    FieldGrammar (*grammar_of)(std::string_view path);
    // A record collection's member, admitted as the model's records take it: its value's type and
    // limits, with their messages. Which members a record may give, and must, the schema says
    // (GenerateField::record_members and record_required).
    void (*admit_record_member)(const Admission& a, const GenerateField& field,
                                std::string_view member, const text::Value& value,
                                const std::string& where);
    // A reader of a record collection's command line, a new one for each command line; none for a
    // collection whose reader is not implemented.
    std::unique_ptr<RecordReader> (*record_reader)(const GenerateField& field);
    // The layer rules by phase, each phase's in order: the source phase's, which only an input
    // layer runs; then those before the implications, and those after.
    std::span<const SourceRule> source_rules;
    std::span<const LayerRule> before_implications;
    std::span<const LayerRule> after_implications;
    // Then the rules that read the layers below.
    std::span<const StackRule> stack_rules;
    // On the merged values: the effective phase's; and the printed configuration's, the
    // serialization phase with what KinoMTL leaves out.
    std::span<const ValuesRule> effective_rules;
    std::span<const ValuesRule> printed_rules;
    // The record rules, on the effective values.
    void (*check_records)(const Model& model, const text::Value& effective);
    // refuse_resource_only_work: a dry run, which reports the model files and does no work,
    // refused when the effective values, or a restart, ask for work.
    void (*refuse_resource_only_work)(const Model& model, const text::Value& effective,
                                      bool restart);
    // A source-only field that its layer rule consumed, as the effective values keep it: the path
    // whose layer gave it, and its value; none when no rule consumed it.
    std::optional<std::pair<std::string, text::Value>> (*consumed_source)(
        const text::Value& effective, std::string_view path);
    // The model's options that shape a restart beside the shared `restart`, which names the run
    // log: with it, the restart request the layers merge (restart_selection.hpp).
    std::span<const std::string_view> restart_options;
    // A restart (config/restart.hpp): the saved run, read from the restart request, each of its
    // options by name, its saved values admitted with `admit`; and the options its stage locks,
    // refused when they changed. Each throws ConfigError.
    std::shared_ptr<const SavedRun> (*read_restart)(
        const Model& model, const text::Value& restart,
        const std::function<void(const text::Value&)>& admit);
    void (*refuse_restart_changes)(const Model& model, const text::Value& current,
                                   const text::Value& parent, std::string_view stage);
};

// A model: its parts, and its options as their files declare them, read once and checked against
// the names the code it runs uses (self_check.hpp), with an index over its options. The index
// points into the schema, so a model is neither copied nor moved: the catalog holds each one.
class Model {
   public:
    // Throws kinomtl::Error when the parts' files do not read or the self-check fails.
    explicit Model(const ModelConfiguration& parts);
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const ModelConfiguration& parts() const noexcept { return parts_; }
    const ModelSchema& schema() const noexcept { return schema_; }
    // The value grammar `path` takes, none without the part (ModelConfiguration::grammar_of).
    FieldGrammar grammar_of(std::string_view path) const {
        return parts_.grammar_of != nullptr ? parts_.grammar_of(path) : FieldGrammar{};
    }
    // The checks the model adds to a field's type's, none without the part.
    void check_value(const Admission& a, const GenerateField& field, const std::string& where,
                     const text::Value& value) const {
        if (parts_.check_value != nullptr) {
            parts_.check_value(a, field, where, value);
        }
    }
    // The catalog's name, as its options file gives it: "ltx2".
    const std::string& name() const noexcept { return schema_.model; }
    // Its options, the shared ones among them, in its layout's order.
    std::span<const GenerateField> fields() const noexcept [[clang::lifetimebound]] {
        return schema_.fields;
    }
    const GenerateField* find_field(std::string_view name) const;
    // Its options' names, sorted, for the suggestions a misspelled one gets.
    const std::vector<std::string>& names() const noexcept { return names_; }
    // The option of `type`: one of a seed action's two targets. Throws kinomtl::Error unless
    // exactly one option is.
    const GenerateField& field_of_type(FieldType type) const;
    // The prefix of its own options' variables: KINOMTL_, its name in capitals, and _
    // (KINOMTL_LTX2_).
    std::string environment_prefix() const;

   private:
    const ModelConfiguration& parts_;
    ModelSchema schema_;
    std::map<std::string, const GenerateField*, std::less<>> by_path_;
    std::vector<std::string> names_;
};

// The catalog (config/models.cpp): the models KinoMTL composes, by name, each read and checked
// when first named, once. default_model() is the one an invocation that names none composes,
// LTX-2; model_names() lists the catalog's names in its order.
std::string_view default_model();
std::span<const std::string_view> model_names();
// Throws kinomtl::Error for a name the catalog lacks, and as Model's constructor throws.
const Model& model_named(std::string_view name);

}  // namespace kinomtl::config
