#include "engine/models/ltx2/adapter_weights.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/adapters/fusion.hpp"
#include "engine/models/ltx2/adapter_keys.hpp"
#include "engine/models/ltx2/adapter_placement.hpp"
#include "engine/runtime/gpu.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::ltx2 {
namespace {

constexpr Require require("LTX-2 adapters: ");

void check_stop(std::stop_token stop) {
    if (stop.stop_requested()) {
        throw Canceled("adapter loading canceled");
    }
}

// A fused weight's finite check, a failure naming the target and the adapters that reach it, so
// that a person knows which strengths to lower or which target to exclude.
void check_fused(const adapters::LoraFusion& weight, std::string_view key,
                 const std::string& sources) {
    try {
        weight.check();
    } catch (const Error& error) {
        std::string remedy = "; lower their strengths";
        const std::string_view base =
            key.ends_with(".weight") ? key.substr(0, key.size() - 7) : key;
        if (const std::optional<std::string> logical = adapter_logical_base(base)) {
            std::string categories;
            for (const std::string& category : adapter_key_categories(*logical)) {
                categories += (categories.empty() ? "" : ", ") + category;
            }
            remedy += ", or exclude one of its categories: " + categories;
        }
        throw Error(std::string(error.what()) + ": " + std::string(key) + ", from " + sources +
                    remedy);
    }
}

// Recognized operations cannot become harmless baggage just because they use another prefix.
bool unsupported_operation(std::string_view key) {
    constexpr std::string_view factors[] = {"lora_mid",
                                            "lora_E",
                                            "lora_magnitude_vector",
                                            "dora_scale",
                                            "ranknum",
                                            "ia3_l",
                                            "oft_blocks",
                                            "oft_R",
                                            "oft_r",
                                            "oft_s",
                                            "boft_R",
                                            "boft_s",
                                            "hra_u",
                                            "fourierft_spectrum",
                                            "diff",
                                            "diff_b",
                                            "w_norm",
                                            "b_norm",
                                            "set_weight",
                                            "on_input",
                                            "rescale",
                                            "a1",
                                            "a2",
                                            "b1",
                                            "b2",
                                            "bm",
                                            "hada_w1_a",
                                            "hada_w1_b",
                                            "hada_w2_a",
                                            "hada_w2_b",
                                            "hada_t1",
                                            "hada_t2",
                                            "lokr_w1",
                                            "lokr_w1_a",
                                            "lokr_w1_b",
                                            "lokr_w2",
                                            "lokr_w2_a",
                                            "lokr_w2_b",
                                            "lokr_t2",
                                            "glora_A",
                                            "glora_B",
                                            "glora_C",
                                            "glora_D",
                                            "glora_E"};
    for (const auto factor : factors) {
        const std::string marker = "." + std::string(factor);
        if (key.ends_with(marker) || key.ends_with(marker + ".weight")) {
            return true;
        }
        const auto at = key.rfind(marker + ".");
        if (at != std::string_view::npos) {
            auto rest = key.substr(at + marker.size() + 1);
            if (rest.ends_with(".weight")) {
                rest.remove_suffix(7);
            }
            if (!rest.empty() && !rest.contains('.')) {
                return true;
            }
        }
    }
    return false;
}

// A vector as the one-row matrix fusion takes; a matrix as it is.
runtime::TensorView as_row(const runtime::TensorView& view) {
    if (view.rank != 1) {
        return view;
    }
    const std::int64_t row[2] = {1, view.numel()};
    return runtime::TensorView::dense(view.dtype, row, view.address, view.host);
}

// A one-row matrix as the vector it was fused from.
runtime::TensorView as_vector(const runtime::TensorView& view) {
    const std::int64_t length[1] = {view.numel()};
    return runtime::TensorView::dense(view.dtype, length, view.address, view.host);
}

// Whether `stem`, a linear's name without .weight, is a transformer block's feed-forward layer,
// and of which stream: true for the audio's.
std::optional<bool> feed_forward_stream(std::string_view stem) {
    if (!stem.contains(".transformer_blocks.")) {
        return std::nullopt;
    }
    for (const std::string_view layer : {".audio_ff.net.0.proj", ".audio_ff.net.2"}) {
        if (stem.ends_with(layer)) return true;
    }
    for (const std::string_view layer : {".ff.net.0.proj", ".ff.net.2"}) {
        if (stem.ends_with(layer)) return false;
    }
    return std::nullopt;
}

// The bias `key` names a linear's: its stem.
std::string_view bias_stem(std::string_view key) {
    return key.substr(0, key.size() - std::string_view(".bias").size());
}

std::optional<ModelGeneration> declared_generation(const adapters::LoraFile& source) {
    const auto& metadata = source.file().metadata();
    const auto found = metadata.find("model_version");
    if (found == metadata.end()) {
        return std::nullopt;
    }
    const std::string_view version = found->second;
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    for (std::size_t i = 0; i + 3 <= version.size(); ++i) {
        const auto part = version.substr(i, 3);
        if ((part == "2.3" || part == "2.5") && (i == 0 || !digit(version[i - 1])) &&
            (i + 3 == version.size() || !digit(version[i + 3]))) {
            return part == "2.3" ? ModelGeneration::ltx23 : ModelGeneration::ltx25;
        }
    }
    return std::nullopt;
}

}  // namespace

AdapterWeights::AdapterWeights(const TransformerFiles& transformer,
                               std::span<const StageAdapter> selections, ModelGeneration generation,
                               bool check_finite, std::stop_token stop)
    : check_finite_(check_finite), stop_(stop) {
    std::vector<AdapterTarget> catalog;
    for (const auto& tensor : transformer.tensors()) {
        catalog.push_back({tensor.name, tensor.shape});
    }
    // The feed-forward biases the transformer lacks (LTX-2.5's), as targets that start at zero:
    // a B bias or bias difference reaches them as diffusers and ComfyUI apply it, to a bias of
    // the LoRA's or of the layer's own.
    std::map<std::string, std::int64_t, std::less<>> missing;
    for (const auto& tensor : transformer.tensors()) {
        const std::string_view name = tensor.name;
        if (!name.ends_with(".weight") || tensor.shape.size() != 2) continue;
        const std::string stem(name.substr(0, name.size() - std::string_view(".weight").size()));
        if (!feed_forward_stream(stem) || transformer.find(stem + ".bias") != nullptr) continue;
        missing.emplace(stem + ".bias", tensor.shape[0]);
        catalog.push_back({stem + ".bias", {tensor.shape[0]}});
    }
    for (const StageAdapter& selection : selections) {
        check_stop(stop_);
        if (selection.strength == 0.0) {
            continue;
        }
        auto [file, configuration] = adapters::load_lora_source(selection.path, check_finite);
        for (const std::string& key : file.unrecognized_tensors()) {
            require(!unsupported_operation(key),
                    "ordinary LoRA weights, their B biases and differences only; unsupported "
                    "operation " +
                        key);
        }
        const auto declared = declared_generation(file);
        const AdapterPlacementPlan plan =
            plan_adapter_placement(file.entries(), catalog,
                                   {.exclude = selection.exclude,
                                    .include = selection.include,
                                    .strength = selection.strength,
                                    .model_generation = generation,
                                    .declared_generation = declared,
                                    .extra_unmapped = file.unrecognized_tensors().size()},
                                   file.differences());
        AdapterReceipt receipt;
        receipt.path = selection.path;
        receipt.strength = selection.strength;
        receipt.exclude = selection.exclude;
        receipt.include = selection.include;
        receipt.step_strengths = selection.step_strengths;
        receipt.file_size = file.file().file_size();
        receipt.modified_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::file_clock::to_sys(std::filesystem::last_write_time(file.path()))
                    .time_since_epoch())
                .count();
        receipt.configuration_source = configuration.source;
        receipt.configuration_json =
            text::dump_json(configuration.values, text::JsonLayout::compact);
        receipt.intrinsic_scales = configuration.intrinsic_scales;
        receipt.training_only_tensors = configuration.training_only_tensors;
        if (declared) {
            receipt.declared_generation = *declared == ModelGeneration::ltx23 ? "2.3" : "2.5";
        }
        receipt.generation_mismatch = plan.generation_mismatch;
        receipt.complete_targets = plan.complete_targets();
        receipt.placed_targets = plan.placed;
        receipt.selected_targets = plan.selected_targets();
        receipt.bias_targets = plan.bias_targets;
        receipt.difference_targets = plan.difference_targets;
        receipt.bare_parameter_targets = plan.bare_parameters;
        receipt.structural_coverage = plan.structural_coverage;
        receipt.effective = plan.effective;
        receipt.target_categories = plan.target_categories;
        receipt.target_blocks = plan.target_blocks;
        receipt.skipped_reasons = plan.skipped_reasons;
        receipt.warnings = plan.warnings;
        if (configuration.scale_unknown && plan.effective) {
            receipt.warnings.emplace_back("PEFT configuration is missing; using direct strength");
        }
        for (const auto& [selected, update] :
             {std::pair{&plan.fusion_entries, AdapterUpdate::pair},
              std::pair{&plan.bias_entries, AdapterUpdate::bias},
              std::pair{&plan.difference_entries, AdapterUpdate::difference}}) {
            for (const auto& [key, entry] : *selected) {
                targets_[key].push_back({sources_.size(), entry, update});
                if (update != AdapterUpdate::pair && missing.contains(key)) {
                    ++receipt.added_biases;
                    (*feed_forward_stream(bias_stem(key)) ? audio_ff_bias_ : video_ff_bias_) = true;
                }
            }
        }
        receipts_.push_back(std::move(receipt));
        sources_.push_back({std::move(file), std::move(configuration), selection.strength});
    }
    // A stream that any of them reaches binds every feed-forward layer with a bias, so its
    // products keep one form: zeros where no update lands.
    for (const auto& [key, width] : missing) {
        if (*feed_forward_stream(bias_stem(key)) ? audio_ff_bias_ : video_ff_bias_) {
            added_biases_.emplace(key, width);
        }
    }
}

std::optional<std::int64_t> AdapterWeights::added_bias(std::string_view key) const {
    const auto found = added_biases_.find(key);
    return found == added_biases_.end() ? std::nullopt : std::optional(found->second);
}

AdapterWeights::Factors::Factors(runtime::Gpu& gpu)
    : gpu_(&gpu), read_(gpu, runtime::Residency::activations) {}

void AdapterWeights::Factors::start(const AdapterWeights& adapters,
                                    const std::function<bool(std::string_view)>& select) {
    finish();
    pairs_.clear();
    pieces_.clear();
    stop_ = adapters.stop_;
    struct Item {
        const Source* source;
        const runtime::TensorInfo* tensor;
        std::size_t* offset;  // where its packed place is recorded
    };
    std::vector<Item> items;
    std::set<std::int64_t> sizes;  // of the identities the differences and B biases need
    for (const auto& [key, selected] : adapters.targets_) {
        if (!select(key)) continue;
        check_stop(stop_);
        for (const Term& term : selected) {
            const Source& source = adapters.sources_[term.source];
            const adapters::LoraFile& file = source.file;
            if (term.update == AdapterUpdate::pair) {
                const auto& entry = file.entries()[term.entry];
                const auto identity = std::pair{file.path(), term.entry};
                if (pairs_.contains(identity)) continue;
                const auto& down = file.file().tensor(entry.down_key);
                const auto& up = file.file().tensor(entry.up_key);
                Pair& pair =
                    pairs_.try_emplace(identity, Pair{entry, down.dtype, up.dtype}).first->second;
                items.push_back({&source, &down, &pair.down_offset});
                items.push_back({&source, &up, &pair.up_offset});
                continue;
            }
            const std::string& name = term.update == AdapterUpdate::bias
                                          ? file.entries()[term.entry].up_bias_key
                                          : file.differences()[term.entry].key;
            const auto& tensor = file.file().tensor(name);
            sizes.insert(tensor.shape.size() == 1 ? 1 : std::min(tensor.shape[0], tensor.shape[1]));
            const auto [found, added] =
                pieces_.try_emplace(std::pair{file.path(), name}, Piece{tensor.dtype});
            if (added) items.push_back({&source, &tensor, &found->second.offset});
        }
    }
    // Immutable and small for the vectors and tables differences carry, they serve later parts.
    for (const std::int64_t size : sizes) {
        if (identities_.contains(size)) continue;
        check_stop(stop_);
        const auto count = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
        std::vector<float> unit(count, 0.0f);
        for (std::size_t i = 0; i < count; i += static_cast<std::size_t>(size) + 1) unit[i] = 1.0f;
        runtime::Buffer identity = runtime::shared_buffer(
            *gpu_, count * sizeof(float), runtime::Residency::activations, "adapter identity");
        identity.bytes().copy_from(std::as_bytes(std::span(unit)));
        identities_.emplace(size, std::move(identity));
    }
    // Pack in file order for contiguous reads. Term order belongs to the overlay, so repeated
    // selections share these bytes while retaining each separately ordered scale.
    std::ranges::sort(items, [](const Item& a, const Item& b) {
        const auto& left = a.source->file.path();
        const auto& right = b.source->file.path();
        return left == right ? a.tensor->offset < b.tensor->offset : left < right;
    });
    std::vector<runtime::FileReadRange> ranges;
    std::size_t total = 0;
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    for (const Item& item : items) {
        check_stop(stop_);
        // File headers need not align their payload. Place each destination independently,
        // retaining the original bytes and allowing vector loads regardless of file offsets.
        require(total <= maximum - 15, "packed factors exceed addressable storage");
        const std::size_t at = (total + 15) / 16 * 16;
        require(item.tensor->size <= maximum - at, "packed factors exceed addressable storage");
        const auto size = static_cast<std::size_t>(item.tensor->size);
        *item.offset = at;
        const runtime::SafetensorsFile& file = item.source->file.file();
        if (!ranges.empty() && ranges.back().file->path() == file.path() &&
            ranges.back().source_offset + ranges.back().size == item.tensor->offset &&
            ranges.back().destination_offset + ranges.back().size == at) {
            ranges.back().size += size;
        } else {
            ranges.push_back({&file, item.tensor->offset, size, at});
        }
        total = at + size;
    }
    if (!ranges.empty()) {
        read_.start(ranges, total);
        reading_ = true;
    }
}

void AdapterWeights::Factors::finish() {
    if (reading_) {
        read_.finish(stop_);
        reading_ = false;
    }
}

adapters::LoraTerm AdapterWeights::Factors::weighted(const std::filesystem::path& path,
                                                     std::size_t entry, double strength) const {
    const auto found = pairs_.find({path, entry});
    require(found != pairs_.end(), "the requested factors are not staged");
    const Pair& pair = found->second;
    const runtime::Buffer& buffer = read_.buffer();
    return adapters::weighted_lora(
        pair.entry,
        runtime::view(buffer, pair.down_dtype, {pair.entry.rank, pair.entry.inputs},
                      pair.down_offset),
        runtime::view(buffer, pair.up_dtype, {pair.entry.outputs, pair.entry.rank}, pair.up_offset),
        strength, adapters::LoraScaling::direct);
}

adapters::LoraTerm AdapterWeights::Factors::dense(const std::filesystem::path& path,
                                                  const std::string& tensor, std::int64_t rows,
                                                  std::int64_t columns, double scale) const {
    const auto found = pieces_.find(std::pair{path, tensor});
    require(found != pieces_.end(), "the requested difference is not staged");
    const std::int64_t size = std::min(rows, columns);
    const auto identity = identities_.find(size);
    require(identity != identities_.end(), "the requested difference's identity is not staged");
    const float stored = static_cast<float>(scale);
    require(std::isfinite(scale) && std::isfinite(stored),
            tensor + " effective scale must fit finite F32");
    const runtime::TensorView values =
        runtime::view(read_.buffer(), found->second.dtype, {rows, columns}, found->second.offset);
    const runtime::TensorView unit =
        runtime::view(identity->second, runtime::DType::f32, {size, size});
    // down [rank, columns] and up [rows, rank]: I [rows, rows] @ D, or D @ I [columns, columns].
    return rows <= columns ? adapters::LoraTerm{values, unit, stored}
                           : adapters::LoraTerm{unit, values, stored};
}

AdapterWeights::Stage::Stage(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
                             const kernels::AdapterFusion& fusion,
                             const runtime::TensorSource& source, const AdapterWeights& adapters,
                             const std::function<bool(std::string_view)>& select,
                             std::vector<runtime::Buffer> recycled, bool direct,
                             std::unique_ptr<Factors> factors)
    : gpu_(gpu),
      kernels_(kernels),
      fusion_(fusion),
      source_(source),
      adapters_(adapters),
      check_finite_(adapters.check_finite_),
      stop_(adapters.stop_),
      factors_(std::move(factors)) {
    check_stop(stop_);
    if (!factors_) {
        factors_ = std::make_unique<Factors>(gpu);
        factors_->start(adapters, select);
    }
    factors_->finish();
    check_stop(stop_);
    // One F32 zero vector, as wide as the widest bias the transformer lacks, for every such bias.
    if (!adapters.added_biases_.empty()) {
        std::int64_t widest = 0;
        for (const auto& [key, width] : adapters.added_biases_) widest = std::max(widest, width);
        zeros_ = runtime::shared_buffer(gpu, static_cast<std::size_t>(widest) * sizeof(float),
                                        runtime::Residency::weights, "adapter zero biases");
        std::ranges::fill(zeros_.bytes().write(), std::byte{0});
    }
    for (const auto& [key, selected] : adapters.targets_) {
        if (!select(key)) {
            continue;
        }
        check_stop(adapters.stop_);
        // An F8 base comes as staged with its scale, which fusion reads as F16 weights. A vector,
        // a bias or a norm's weight, is fused as its one-row matrix; a bias the transformer lacks
        // from zeros.
        runtime::TensorView base;
        float base_scale = 1.0f;
        if (const std::optional<std::int64_t> width = adapters.added_bias(key)) {
            base = zero_bias(*width);
        } else if (const std::optional<runtime::ScaledTensor> f8 = source.scaled(key)) {
            base = f8->values;
            base_scale = f8->scale;
        } else {
            base = source.view(key);
        }
        const bool vector = base.rank == 1;
        base = as_row(base);
        std::vector<adapters::LoraTerm> terms;
        terms.reserve(selected.size());
        std::string sources;
        for (const Term& term : selected) {
            check_stop(adapters.stop_);
            const Source& input = adapters.sources_[term.source];
            const std::filesystem::path& path = input.file.path();
            // Repeated selections share the immutable factors, but remain ordered terms. A B bias
            // takes its pair's scale, as PEFT applies it; a difference, the strength alone.
            switch (term.update) {
                case AdapterUpdate::pair:
                    terms.push_back(factors_->weighted(
                        path, term.entry,
                        input.strength * input.configuration.intrinsic_scales[term.entry]));
                    break;
                case AdapterUpdate::bias:
                    terms.push_back(factors_->dense(
                        path, input.file.entries()[term.entry].up_bias_key, base.dim(0),
                        base.dim(1),
                        input.strength * input.configuration.intrinsic_scales[term.entry]));
                    break;
                case AdapterUpdate::difference:
                    terms.push_back(factors_->dense(path, input.file.differences()[term.entry].key,
                                                    base.dim(0), base.dim(1), input.strength));
                    break;
            }
            sources += (sources.empty() ? "" : ", ") + text::display_bytes(path.string()) +
                       " at strength " + text::shortest(input.strength);
        }
        // A direct stage's targets, the tables, embeddings, biases and norms among them, are fused
        // into the storage their owners register as they prepare, on the GPU and after the bind.
        if (direct) {
            planned_.emplace(key, Planned{base, base_scale, std::move(terms), std::move(sources)});
            continue;
        }
        // Linear operands, norm weights and the keyframe embedding are F16. Modulation tables and
        // biases remain F32.
        const auto dtype = key.ends_with(".weight") || key.ends_with("keyframes_abs_pos_embedding")
                               ? runtime::DType::f16
                               : runtime::DType::f32;
        const auto bytes = std::max<std::size_t>(
            static_cast<std::size_t>(base.numel()) * runtime::dtype_size(dtype), 16);
        const auto reusable = std::ranges::find_if(
            recycled, [&](const auto& buffer) { return buffer.valid() && buffer.size() == bytes; });
        runtime::Buffer output;
        if (reusable != recycled.end()) output = std::move(*reusable);
        fused_.emplace(key, Fused{adapters::LoraFusion(gpu, kernels, fusion, base, terms, dtype,
                                                       {.check_finite = adapters.check_finite_},
                                                       std::move(output), base_scale),
                                  std::move(sources), vector});
    }
}

runtime::TensorView AdapterWeights::Stage::view(std::string_view name) const {
    const auto found = fused_.find(name);
    if (found == fused_.end()) {
        // A bias the transformer lacks: zeros, which a direct stage's owner fuses from.
        if (const std::optional<std::int64_t> width = adapters_.added_bias(name)) {
            return zero_bias(*width);
        }
        return source_.view(name);
    }
    const runtime::TensorView fused = found->second.weight.view();
    return found->second.vector ? as_vector(fused) : fused;
}

std::optional<runtime::ScaledTensor> AdapterWeights::Stage::scaled(std::string_view name) const {
    return fused_.contains(name) || adapters_.added_bias(name) ? std::nullopt
                                                               : source_.scaled(name);
}

runtime::TensorView AdapterWeights::Stage::zero_bias(std::int64_t width) const {
    return runtime::view(zeros_, runtime::DType::f32, {width});
}

bool AdapterWeights::Stage::prepare(std::string_view label, const runtime::TensorView& original,
                                    const kernels::WeightLayout& layout,
                                    const runtime::TensorView& destination) {
    // A linear layer's label names its weight without ".weight"; a table, a bias or a norm's
    // weight, its own tensor.
    auto found = planned_.find(std::string(label) + ".weight");
    if (found == planned_.end()) found = planned_.find(label);
    if (found == planned_.end()) return false;
    check_stop(stop_);
    const auto& plan = found->second;
    require(original.address == plan.base.address && original.dtype == plan.base.dtype &&
                original.same_shape(plan.base),
            "direct fusion must prepare the original checkpoint weight");
    direct_.push_back(
        {found->first, plan.sources,
         adapters::LoraFusion(gpu_, kernels_, fusion_, plan.base, plan.terms, destination, layout,
                              adapters::LoraFusionOptions{.check_finite = check_finite_},
                              plan.base_scale)});
    return true;
}

bool AdapterWeights::Stage::pending() const noexcept { return !direct_.empty() || !fused_.empty(); }

void AdapterWeights::Stage::encode(runtime::CommandBuffer& commands) const {
    // Every fusion's pipeline at once: one at a time, Metal took 1.8 s to compile a transformer's
    // cold, about 60 ms each.
    std::vector<std::function<void()>> builds;
    for (const auto& [key, value] : fused_) {
        builds.emplace_back([&weight = value.weight] { weight.build_pipeline(); });
    }
    for (const Direct& direct : direct_) {
        builds.emplace_back([&weight = direct.weight] { weight.build_pipeline(); });
    }
    runtime::run_concurrently(builds);
    for (const auto& [key, value] : fused_) value.weight.encode(commands);
    for (const Direct& direct : direct_) direct.weight.encode(commands);
}

void AdapterWeights::Stage::release_scratch() noexcept {
    for (auto& [key, value] : fused_) value.weight.release_scratch();
    for (Direct& direct : direct_) direct.weight.release_scratch();
}

void AdapterWeights::Stage::check() const {
    for (const auto& [key, value] : fused_) check_fused(value.weight, key, value.sources);
    for (const Direct& direct : direct_) check_fused(direct.weight, direct.key, direct.sources);
}

std::vector<runtime::Buffer> AdapterWeights::Stage::take_results() {
    std::vector<runtime::Buffer> buffers;
    buffers.reserve(fused_.size());
    for (auto& [key, value] : fused_) buffers.push_back(value.weight.take_result());
    return buffers;
}

std::unique_ptr<AdapterWeights::Factors> AdapterWeights::Stage::take_factors() {
    return std::move(factors_);
}

}  // namespace kinomtl::ltx2
