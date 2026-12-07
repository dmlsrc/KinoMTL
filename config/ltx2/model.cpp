#include "config/ltx2/model.hpp"

#include "config/layer_rules.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/adapter_records.hpp"
#include "config/ltx2/chunks.hpp"
#include "config/ltx2/coherence.hpp"
#include "config/ltx2/draft.hpp"
#include "config/ltx2/duration.hpp"
#include "config/ltx2/field_rules.hpp"
#include "config/ltx2/image_conditions.hpp"
#include "config/ltx2/model_sources.hpp"
#include "config/ltx2/record_rules.hpp"
#include "config/ltx2/reference_video.hpp"
#include "config/ltx2/resource_only.hpp"
#include "config/ltx2/restart.hpp"
#include "config/ltx2/schema_files.hpp"
#include "config/ltx2/stage_locks.hpp"
#include "config/ltx2/tiling.hpp"
#include "config/value_paths.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// The layer rules LTX-2's schema declares, the shared ones among them: the prompt file and the
// tiling's input in the source phase; seed against seeds, and the sigma windows' one spelling,
// before the implications; after them the duration, the tiling's mode, the output's name and the
// model sources; then, reading the layers below, the draft's and the refiner's options, AdaIN's,
// temporal coherence's, an automatic duration turned off, a chunk layout turned off, and a
// reference video cleared.
constexpr SourceRule kSourceRules[] = {prompt_file_rule, chunk_prompt_files_rule,
                                       tiling_input_rule};
constexpr LayerRule kBeforeImplications[] = {seed_selection, adapter_window_spelling,
                                             stage_adapter_window_spelling,
                                             coherence_window_spelling};
constexpr LayerRule kAfterImplications[] = {duration_selection, tiling_selection, output_selection,
                                            source_selection};
constexpr StackRule kStackRules[] = {
    draft_and_refiner_selection,  adain_selection, coherence_selection,
    automatic_duration_selection, chunk_selection, reference_video_selection};
// The effective values drop the tile sizes that their tiling mode ignores and an automatic
// duration's bounds under given frames; the printed configuration also leaves out the frames that
// a duration replaces and writes cleared frames and duration as auto_duration.
constexpr ValuesRule kEffectiveRules[] = {drop_inactive_tiling, drop_inactive_duration_bounds};
constexpr ValuesRule kPrintedRules[] = {drop_inactive_tiling, drop_inactive_duration_bounds,
                                        duration_serialization};
// The options of a restart request beside the run log: the stage, the latents' stage and a latent
// station to read instead.
constexpr std::string_view kRestartOptions[] = {"restart_from"_option, "latent_stage"_option,
                                                "restart_latents"_option, "stage2_start"_option};

}  // namespace

const ModelConfiguration& configuration() {
    static const ModelConfiguration model{
        .files = schema_files,
        .check_value = check_value,
        .grammar_of = grammar_of,
        .admit_record_member =
            [](const Admission& a, const GenerateField& field, std::string_view member,
               const text::Value& value, const std::string& where) {
                if (field.type == FieldType::adapters) {
                    admit_adapter_member(a, member, value, where);
                } else {
                    admit_record_member(a, field, member, value, where);
                }
            },
        .record_reader =
            [](const GenerateField& field) {
                return field.type == FieldType::adapters ? adapter_record_reader()
                                                         : record_reader(field);
            },
        .source_rules = kSourceRules,
        .before_implications = kBeforeImplications,
        .after_implications = kAfterImplications,
        .stack_rules = kStackRules,
        .effective_rules = kEffectiveRules,
        .printed_rules = kPrintedRules,
        .check_records = check_records,
        .refuse_resource_only_work = refuse_resource_only_work,
        .consumed_source = consumed_source,
        .restart_options = kRestartOptions,
        .read_restart = read_restart,
        .refuse_restart_changes = refuse_restart_changes,
    };
    return model;
}

}  // namespace kinomtl::config::ltx2
