#include "config/ltx2/adapter_report.hpp"

#include <format>
#include <string>
#include <utility>
#include <vector>

#include "config/fingerprints.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

std::string step_list_text(std::span<const double> strengths) {
    std::vector<std::string> spelled;
    for (const double strength : strengths) {
        spelled.push_back(text::shortest(strength));
    }
    return text::join(spelled, ", ");
}

}  // namespace

std::string adapter_schedule_text(const kinomtl::ltx2::AdapterSelection& entry,
                                  std::span<const float> draft, std::span<const float> refine) {
    std::string out;
    for (const auto& [stage, sigmas] : {std::pair{1, draft}, std::pair{2, refine}}) {
        if (sigmas.empty()) {
            continue;
        }
        if (!out.empty()) {
            out += ", ";
        }
        out +=
            std::format("stage {} at {}", stage, text::shortest(entry.strength_for_stage(stage)));
        if (const auto& window = entry.window_for_stage(stage); !window.empty()) {
            out += " in window " + kinomtl::ltx2::sigma_window_text(window);
        }
        out += ", step strengths [" + step_list_text(entry.step_strengths(stage, sigmas)) + "]";
    }
    return out;
}

text::Value adapter_strengths_record(std::span<const double> strengths) {
    text::Value steps = text::Value::make_array();
    for (const double strength : strengths) {
        steps.items().push_back(text::Value::from_real(strength));
    }
    return steps;
}

text::Value adapter_report(const kinomtl::ltx2::AdapterReceipt& receipt) {
    using text::Value;
    Value out;
    out.set("stage", Value::from_integer(receipt.stage));
    Value source;
    source.set("path", Value::from_string(receipt.path.string()));
    source.set("size", Value::from_integer(receipt.file_size));
    source.set("modified_ns", Value::from_integer(receipt.modified_ns));
    source.set("configuration_source", Value::from_string(receipt.configuration_source));
    // The configuration as its JSON text: a downloaded file's keys are its own, and one such as
    // "$bytes" must not read as a stored byte string in the run log.
    source.set("configuration", receipt.configuration_json.empty()
                                    ? Value()
                                    : Value::from_string(receipt.configuration_json));
    out.set("source_fingerprint", Value::from_string("source:" + payload_digest(source)));
    out.set("source", std::move(source));
    out.set("strength", Value::from_real(receipt.strength));
    // Only an entry whose strength goes by step, by a sigma window or a list, has its strength at
    // each of the stage's steps.
    if (!receipt.step_strengths.empty()) {
        out.set("step_strengths", adapter_strengths_record(receipt.step_strengths));
    }
    const auto strings = [](const auto& items) {
        Value list = Value::make_array();
        for (const auto& item : items) {
            list.items().push_back(Value::from_string(item));
        }
        return list;
    };
    const auto counts = [](const auto& items) {
        Value values;
        for (const auto& [key, count] : items) {
            values.set(key, Value::from_integer(count));
        }
        return values;
    };
    out.set("exclude", strings(receipt.exclude));
    out.set("include", strings(receipt.include));
    out.set("warnings", strings(receipt.warnings));
    out.set("declared_generation", Value::string_or_null(receipt.declared_generation));
    out.set("generation_mismatch", receipt.generation_mismatch
                                       ? Value::from_bool(*receipt.generation_mismatch)
                                       : Value::make_null());
    out.set("complete_targets", Value::from_integer(receipt.complete_targets));
    out.set("placed_targets", Value::from_integer(receipt.placed_targets));
    out.set("selected_targets", Value::from_integer(receipt.selected_targets));
    out.set("bare_parameter_targets", Value::from_integer(receipt.bare_parameter_targets));
    out.set("bias_targets", Value::from_integer(receipt.bias_targets));
    out.set("difference_targets", Value::from_integer(receipt.difference_targets));
    out.set("added_biases", Value::from_integer(receipt.added_biases));
    out.set("training_only_tensors", Value::from_integer(receipt.training_only_tensors));
    out.set("structural_coverage", Value::from_real(receipt.structural_coverage));
    out.set("effective", Value::from_bool(receipt.effective));
    out.set("target_categories", counts(receipt.target_categories));
    // Each block's selected targets, in block order, its number as the key.
    Value blocks;
    for (const auto& [block, count] : receipt.target_blocks) {
        blocks.set(std::to_string(block), Value::from_integer(count));
    }
    out.set("target_blocks", std::move(blocks));
    out.set("skipped_reasons", counts(receipt.skipped_reasons));
    Value scales = Value::make_array();
    for (double scale : receipt.intrinsic_scales) {
        scales.items().push_back(Value::from_real(scale));
    }
    out.set("intrinsic_scales", std::move(scales));
    return out;
}

text::Value marked_entry_report(const kinomtl::ltx2::AdapterSelection& selection,
                                std::size_t entry) {
    using text::Value;
    Value out;
    out.set("entry", Value::from_integer(static_cast<__int128>(entry)));
    out.set("path", Value::from_string(selection.path.string()));
    out.set("stage1_strength", Value::from_real(selection.strength_for_stage(1)));
    out.set("stage2_strength", Value::from_real(selection.strength_for_stage(2)));
    return out;
}

}  // namespace kinomtl::config::ltx2
