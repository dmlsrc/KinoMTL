// Placement of already-classified ordinary LoRA entries, their B biases and full differences
// against the active transformer's targets. This layer selects compatible targets without loading
// factor values or dispatching GPU work.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/adapters/lora.hpp"
#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::ltx2 {

struct AdapterTarget {
    std::string key;  // the native checkpoint's exact .weight key, or a bare parameter
    std::vector<std::int64_t> shape;
    bool transposed = false;  // physical [in, out] storage instead of [out, in]
    bool quantized = false;   // must fuse before packing a target into a quantized format
};

enum class AdapterPlacementStatus {
    placed,
    excluded,
    not_included,
    unmapped,
    missing,
    shape_mismatch
};

// What an operation updates: a weight (or bare parameter) by its LoRA pair, a bias by a pair's B
// bias, or a tensor by a full difference.
enum class AdapterUpdate { pair, bias, difference };

struct AdapterPlacement {
    std::size_t entry = 0;  // index in the LoRA inventory, or in the differences for a difference
    std::string key;        // native target, empty when unmapped, excluded or not included
    AdapterPlacementStatus status = AdapterPlacementStatus::unmapped;
    bool transposed = false;
    AdapterUpdate update = AdapterUpdate::pair;
};

struct AdapterPlacementOptions {
    std::string prefix = "model.diffusion_model.";
    bool include_audio = true;
    std::span<const std::string> exclude;  // terms parse_adapter_term reads
    std::span<const std::string> include;  // none: every target
    double strength = 1.0;
    std::optional<ModelGeneration> model_generation;
    std::optional<ModelGeneration> declared_generation;
    // Unrelated tensors reported by format classification. This count does not admit unsupported
    // algorithms; classification must reject those beforehand.
    std::size_t extra_unmapped = 0;
};

struct AdapterPlacementPlan {
    // Per-source decisions for receipts, one per operation: the pairs at their inventory indices,
    // then the B biases, then the differences, each in inventory order.
    // Fusion uses the entry maps: aliases within one source resolve once, with the last entry in
    // inventory order replacing an earlier alias. A tensor that two kinds of operation in one
    // source would update is an error.
    std::vector<AdapterPlacement> targets;
    std::map<std::string, std::size_t> fusion_entries;      // native target to source entry index
    std::map<std::string, std::size_t> bias_entries;        // native bias to source entry index
    std::map<std::string, std::size_t> difference_entries;  // native tensor to difference index
    std::size_t resolved = 0, present = 0, placed = 0, excluded = 0, not_included = 0;
    std::size_t unmapped = 0, missing = 0, shape_mismatched = 0, bare_parameters = 0;
    std::size_t bias_targets = 0, difference_targets = 0;  // placed B biases and differences
    std::map<std::string, std::size_t> target_categories, skipped_reasons;
    std::map<std::int64_t, std::size_t> target_blocks;  // resolved operations per block
    std::optional<bool> generation_mismatch;
    double structural_coverage = 0.0;
    bool effective = false;
    std::vector<std::string> warnings;

    std::size_t complete_targets() const noexcept;
    std::size_t selected_targets() const noexcept;  // the tensors fusion updates
};

// Missing/unmapped targets and shape mismatches are skipped. The include and exclude terms
// precede target lookup: with include terms, a target none of them matches is not included; a
// target an exclude term matches is excluded, include or not. A term that matches no target of
// the source is a warning. Bare parameters and transposed dense targets are supported. A pair's B
// bias goes to the bias beside the weight it placed, and is otherwise skipped as that weight is. A
// difference's tensor part goes to the target's weight, or to the target itself as a bare
// parameter; its bias part to the bias beside the weight; it must have its tensor's shape.
// Generation mismatch, low coverage and zero effective placement are receipt outcomes, not
// admission failures. Empty or invalid inventories, invalid terms or strengths and selected
// quantized targets are errors.
AdapterPlacementPlan plan_adapter_placement(
    std::span<const adapters::LoraEntry> entries, std::span<const AdapterTarget> targets,
    const AdapterPlacementOptions& options = {},
    std::span<const adapters::DifferenceEntry> differences = {});

}  // namespace kinomtl::ltx2
