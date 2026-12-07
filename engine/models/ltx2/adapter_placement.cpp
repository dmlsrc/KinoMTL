#include "engine/models/ltx2/adapter_placement.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/models/ltx2/adapter_keys.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::ltx2 {

namespace {

constexpr Require require("LTX-2 adapter placement: ");

}  // namespace

std::size_t AdapterPlacementPlan::complete_targets() const noexcept {
    return placed + excluded + not_included + unmapped + missing + shape_mismatched;
}

std::size_t AdapterPlacementPlan::selected_targets() const noexcept {
    return fusion_entries.size() + bias_entries.size() + difference_entries.size();
}

AdapterPlacementPlan plan_adapter_placement(
    std::span<const adapters::LoraEntry> entries, std::span<const AdapterTarget> targets,
    const AdapterPlacementOptions& options,
    std::span<const adapters::DifferenceEntry> differences) {
    require(!entries.empty() || !differences.empty(),
            "no complete ordinary LoRA pairs or differences");
    require(std::isfinite(options.strength), "strength must be finite");
    const auto parsed = [](std::span<const std::string> terms) {
        std::vector<AdapterTerm> out;
        for (const std::string& term : terms) {
            out.push_back(parse_adapter_term(term));
        }
        return out;
    };
    const std::vector<AdapterTerm> include = parsed(options.include);
    const std::vector<AdapterTerm> exclude = parsed(options.exclude);
    // Whether each term matched a target of this source, before the other terms decide.
    std::vector<bool> include_matched(include.size()), exclude_matched(exclude.size());
    std::map<std::string_view, const AdapterTarget*> catalog;
    for (const AdapterTarget& target : targets) {
        require(catalog.emplace(target.key, &target).second, "duplicate target " + target.key);
    }
    const auto find = [&](std::string_view key) -> const AdapterTarget* {
        const auto found = catalog.find(key);
        return found == catalog.end() ? nullptr : found->second;
    };
    AdapterPlacementPlan plan;
    plan.unmapped = options.extra_unmapped;
    if (plan.unmapped != 0) {
        plan.target_categories["unmapped"] = plan.unmapped;
        plan.skipped_reasons["unmapped"] = plan.unmapped;
    }
    // Whether any of `terms` matches, each one that does marked in `matched`.
    const auto any_match = [](std::span<const AdapterTerm> terms, std::vector<bool>& matched,
                              const std::set<std::string>& categories,
                              std::optional<std::int64_t> block) {
        bool any = false;
        for (std::size_t i = 0; i < terms.size(); ++i) {
            if (terms[i].matches(categories, block)) {
                matched[i] = true;
                any = true;
            }
        }
        return any;
    };
    // An operation's native base name, its categories and block counted; nothing, counted as a
    // skip, when its source name is unmapped, no include term matches it or an exclude term does.
    const auto resolve = [&](std::string_view source,
                             AdapterPlacement& placement) -> std::optional<std::string> {
        const auto logical = adapter_logical_base(source, options.include_audio);
        if (!logical) {
            ++plan.unmapped;
            ++plan.target_categories["unmapped"];
            ++plan.skipped_reasons["unmapped"];
            return std::nullopt;
        }
        const auto categories = adapter_key_categories(*logical);
        const auto block = adapter_key_block(*logical);
        const bool included =
            any_match(include, include_matched, categories, block) || include.empty();
        const bool excluded = any_match(exclude, exclude_matched, categories, block);
        if (excluded) {
            ++plan.excluded;
            ++plan.skipped_reasons["excluded"];
            placement.status = AdapterPlacementStatus::excluded;
            return std::nullopt;
        }
        if (!included) {
            ++plan.not_included;
            ++plan.skipped_reasons["not_included"];
            placement.status = AdapterPlacementStatus::not_included;
            return std::nullopt;
        }
        for (const auto& category : categories) {
            ++plan.target_categories[category];
        }
        if (block) {
            ++plan.target_blocks[*block];
        }
        ++plan.resolved;
        return options.prefix + adapter_checkpoint_base(*logical);
    };
    // A resolved operation on `target`, missing when there is none, placed when the target has
    // its shape. A later alias in the source replaces an earlier one's entry.
    const auto place = [&](AdapterPlacement& placement, const AdapterTarget* target,
                           std::span<const std::int64_t> shape,
                           std::map<std::string, std::size_t>& selected, std::size_t index) {
        if (target == nullptr) {
            ++plan.missing;
            ++plan.skipped_reasons["missing_target"];
            placement.status = AdapterPlacementStatus::missing;
            return false;
        }
        selected.erase(placement.key);
        require(!target->quantized, "fuse before quantizing target " + target->key);
        ++plan.present;
        placement.transposed = target->transposed;
        if (!std::ranges::equal(target->shape, shape)) {
            ++plan.shape_mismatched;
            ++plan.skipped_reasons["shape_mismatch"];
            placement.status = AdapterPlacementStatus::shape_mismatch;
            return false;
        }
        ++plan.placed;
        selected[placement.key] = index;
        placement.status = AdapterPlacementStatus::placed;
        return true;
    };
    // A weight's key, or the bare parameter's when the target names one: a table, say.
    const auto weight_or_parameter = [&](const std::string& base, AdapterPlacement& placement) {
        placement.key = base + ".weight";
        const AdapterTarget* target = find(placement.key);
        if (target == nullptr) {
            target = find(base);
            if (target != nullptr) {
                placement.key = base;
                ++plan.bare_parameters;
            }
        }
        return target;
    };
    std::vector<AdapterPlacement> biases;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const auto& entry = entries[index];
        require(entry.rank > 0 && entry.inputs > 0 && entry.outputs > 0,
                "invalid matrix dimensions for " + entry.target);
        AdapterPlacement placement{.entry = index};
        if (const auto base = resolve(entry.target, placement)) {
            const AdapterTarget* target = weight_or_parameter(*base, placement);
            const bool transposed = target != nullptr && target->transposed;
            const std::array<std::int64_t, 2> shape{transposed ? entry.inputs : entry.outputs,
                                                    transposed ? entry.outputs : entry.inputs};
            place(placement, target, shape, plan.fusion_entries, index);
            // A later alias's pair replaces an earlier one's B bias too, with its own or none.
            plan.bias_entries.erase(*base + ".bias");
        }
        const AdapterPlacementStatus weight = placement.status;
        plan.targets.push_back(std::move(placement));
        if (entry.up_bias_key.empty()) {
            continue;
        }
        // The B bias goes to the bias beside the pair's weight; the bias of a weight that does
        // not fit is skipped with it.
        AdapterPlacement bias{.entry = index, .update = AdapterUpdate::bias};
        if (const auto base = resolve(entry.target, bias)) {
            bias.key = *base + ".bias";
            if (weight == AdapterPlacementStatus::shape_mismatch) {
                ++plan.shape_mismatched;
                ++plan.skipped_reasons["shape_mismatch"];
                bias.status = AdapterPlacementStatus::shape_mismatch;
            } else if (place(bias, find(bias.key), std::array{entry.outputs}, plan.bias_entries,
                             index)) {
                ++plan.bias_targets;
            }
        }
        biases.push_back(std::move(bias));
    }
    // The pairs' records keep their inventory indices; the B biases' and differences' follow.
    plan.targets.insert(plan.targets.end(), std::make_move_iterator(biases.begin()),
                        std::make_move_iterator(biases.end()));
    for (std::size_t index = 0; index < differences.size(); ++index) {
        const auto& difference = differences[index];
        AdapterPlacement placement{.entry = index, .update = AdapterUpdate::difference};
        if (const auto base = resolve(difference.target, placement)) {
            const AdapterTarget* target = nullptr;
            if (difference.part == adapters::DifferencePart::bias) {
                placement.key = *base + ".bias";
                target = find(placement.key);
            } else {
                target = weight_or_parameter(*base, placement);
            }
            if (place(placement, target, difference.shape, plan.difference_entries, index)) {
                ++plan.difference_targets;
            }
        }
        plan.targets.push_back(std::move(placement));
    }
    // Two kinds of operation from one source on one tensor, which the reader refuses on one
    // target, refused when aliases bring them to one tensor too.
    for (const auto& [key, index] : plan.difference_entries) {
        require(!plan.fusion_entries.contains(key) && !plan.bias_entries.contains(key),
                key + " receives more than one update from one source");
    }
    if (options.model_generation && options.declared_generation) {
        plan.generation_mismatch = options.model_generation != options.declared_generation;
    }
    plan.structural_coverage =
        static_cast<double>(plan.placed) / static_cast<double>(plan.complete_targets());
    plan.effective = options.strength != 0.0 && plan.selected_targets() != 0;
    if (plan.unmapped != 0) {
        plan.warnings.push_back(std::to_string(plan.unmapped) +
                                " operations or tensors are unmapped");
    }
    if (plan.missing != 0) {
        plan.warnings.push_back(std::to_string(plan.missing) +
                                " targets are absent from this model");
    }
    if (plan.shape_mismatched != 0) {
        plan.warnings.push_back(std::to_string(plan.shape_mismatched) +
                                " targets have incompatible shapes");
    }
    for (std::size_t i = 0; i < include.size(); ++i) {
        if (!include_matched[i]) {
            plan.warnings.push_back("include term " + text::shown(options.include[i]) +
                                    " matches no target of this adapter");
        }
    }
    for (std::size_t i = 0; i < exclude.size(); ++i) {
        if (!exclude_matched[i]) {
            plan.warnings.push_back("exclude term " + text::shown(options.exclude[i]) +
                                    " matches no target of this adapter");
        }
    }
    // Low coverage among the targets the terms keep: a target left out on purpose is not a gap.
    const std::size_t kept = plan.complete_targets() - plan.excluded - plan.not_included;
    if (!plan.effective) {
        plan.warnings.emplace_back("no effective merge (0% effective placement)");
    } else if (kept != 0 && static_cast<double>(plan.placed) / static_cast<double>(kept) < 0.5) {
        plan.warnings.emplace_back("low target coverage (below 50%)");
    }
    return plan;
}

}  // namespace kinomtl::ltx2
