#include "engine/models/ltx2/transformer_files.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <set>
#include <system_error>
#include <utility>

#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::SafetensorsFile;
using runtime::TensorInfo;
using runtime::TensorView;

constexpr Require require;

constexpr std::string_view kIndex = kDiffusersIndex;
constexpr std::string_view kSingle = kDiffusersSingle;
// Far above any transformer's index, about 300 KB for LTX-2.3's 4,186 tensors.
constexpr std::size_t kMaxIndexBytes = std::size_t{64} << 20;

// Diffusers' names of the LTX-2 transformer, part by part. Each module of the transformer, or of a
// block, is a linear layer, an AdaLN timestep path, one tensor, an attention or a feed-forward,
// and holds that kind's parameters; the blocks hold the block parts. A name is the module's, a
// dot and a parameter's; a tensor's is the module's alone.
enum class Part { linear, adaln, tensor, attention, feed_forward, blocks };

struct Renamed {
    std::string_view diffusers;
    std::string_view native;
    Part part = Part::tensor;
};

constexpr std::array kGlobals = {
    Renamed{"proj_in", "patchify_proj", Part::linear},
    Renamed{"audio_proj_in", "audio_patchify_proj", Part::linear},
    Renamed{"proj_out", "proj_out", Part::linear},
    Renamed{"audio_proj_out", "audio_proj_out", Part::linear},
    Renamed{"time_embed", "adaln_single", Part::adaln},
    Renamed{"audio_time_embed", "audio_adaln_single", Part::adaln},
    Renamed{"prompt_adaln", "prompt_adaln_single", Part::adaln},
    Renamed{"audio_prompt_adaln", "audio_prompt_adaln_single", Part::adaln},
    Renamed{"av_cross_attn_video_scale_shift", "av_ca_video_scale_shift_adaln_single", Part::adaln},
    Renamed{"av_cross_attn_audio_scale_shift", "av_ca_audio_scale_shift_adaln_single", Part::adaln},
    Renamed{"av_cross_attn_video_a2v_gate", "av_ca_a2v_gate_adaln_single", Part::adaln},
    Renamed{"av_cross_attn_audio_v2a_gate", "av_ca_v2a_gate_adaln_single", Part::adaln},
    Renamed{"scale_shift_table", "scale_shift_table", Part::tensor},
    Renamed{"audio_scale_shift_table", "audio_scale_shift_table", Part::tensor},
    Renamed{"keyframes_abs_pos_embedding", "keyframes_abs_pos_embedding", Part::tensor},
    Renamed{"transformer_blocks", "transformer_blocks", Part::blocks},
};

constexpr std::array kBlockParts = {
    Renamed{"attn1", "attn1", Part::attention},
    Renamed{"attn2", "attn2", Part::attention},
    Renamed{"audio_attn1", "audio_attn1", Part::attention},
    Renamed{"audio_attn2", "audio_attn2", Part::attention},
    Renamed{"audio_to_video_attn", "audio_to_video_attn", Part::attention},
    Renamed{"video_to_audio_attn", "video_to_audio_attn", Part::attention},
    Renamed{"ff", "ff", Part::feed_forward},
    Renamed{"audio_ff", "audio_ff", Part::feed_forward},
    Renamed{"scale_shift_table", "scale_shift_table", Part::tensor},
    Renamed{"prompt_scale_shift_table", "prompt_scale_shift_table", Part::tensor},
    Renamed{"audio_scale_shift_table", "audio_scale_shift_table", Part::tensor},
    Renamed{"audio_prompt_scale_shift_table", "audio_prompt_scale_shift_table", Part::tensor},
    Renamed{"video_a2v_cross_attn_scale_shift_table", "scale_shift_table_a2v_ca_video",
            Part::tensor},
    Renamed{"audio_a2v_cross_attn_scale_shift_table", "scale_shift_table_a2v_ca_audio",
            Part::tensor},
};

constexpr std::array kLinearParameters = {Renamed{"weight", "weight"}, Renamed{"bias", "bias"}};

constexpr std::array kAdaLnParameters = {
    Renamed{"emb.timestep_embedder.linear_1.weight", "emb.timestep_embedder.linear_1.weight"},
    Renamed{"emb.timestep_embedder.linear_1.bias", "emb.timestep_embedder.linear_1.bias"},
    Renamed{"emb.timestep_embedder.linear_2.weight", "emb.timestep_embedder.linear_2.weight"},
    Renamed{"emb.timestep_embedder.linear_2.bias", "emb.timestep_embedder.linear_2.bias"},
    Renamed{"linear.weight", "linear.weight"},
    Renamed{"linear.bias", "linear.bias"},
};

constexpr std::array kAttentionParameters = {
    Renamed{"to_q.weight", "to_q.weight"},
    Renamed{"to_q.bias", "to_q.bias"},
    Renamed{"to_k.weight", "to_k.weight"},
    Renamed{"to_k.bias", "to_k.bias"},
    Renamed{"to_v.weight", "to_v.weight"},
    Renamed{"to_v.bias", "to_v.bias"},
    Renamed{"to_out.0.weight", "to_out.0.weight"},
    Renamed{"to_out.0.bias", "to_out.0.bias"},
    Renamed{"to_gate_logits.weight", "to_gate_logits.weight"},
    Renamed{"to_gate_logits.bias", "to_gate_logits.bias"},
    Renamed{"norm_q.weight", "q_norm.weight"},
    Renamed{"norm_k.weight", "k_norm.weight"},
};

constexpr std::array kFeedForwardParameters = {
    Renamed{"net.0.proj.weight", "net.0.proj.weight"},
    Renamed{"net.0.proj.bias", "net.0.proj.bias"},
    Renamed{"net.2.weight", "net.2.weight"},
    Renamed{"net.2.bias", "net.2.bias"},
};

template <std::size_t N>
const Renamed* lookup(const std::array<Renamed, N>& table, std::string_view diffusers) {
    const auto found = std::ranges::find(table, diffusers, &Renamed::diffusers);
    return found == table.end() ? nullptr : &*found;
}

// The parameter `rest` of a module of kind `part`, renamed; a tensor module has none.
std::optional<std::string_view> parameter(Part part, std::optional<std::string_view> rest) {
    const Renamed* found = nullptr;
    switch (part) {
        case Part::tensor:
            return rest ? std::nullopt : std::optional<std::string_view>(std::string_view());
        case Part::linear:
            found = rest ? lookup(kLinearParameters, *rest) : nullptr;
            break;
        case Part::adaln:
            found = rest ? lookup(kAdaLnParameters, *rest) : nullptr;
            break;
        case Part::attention:
            found = rest ? lookup(kAttentionParameters, *rest) : nullptr;
            break;
        case Part::feed_forward:
            found = rest ? lookup(kFeedForwardParameters, *rest) : nullptr;
            break;
        case Part::blocks:
            break;
    }
    return found != nullptr ? std::optional(found->native) : std::nullopt;
}

// `name` split at its first dot: what comes before, and what after or nothing without a dot.
std::pair<std::string_view, std::optional<std::string_view>> first_part(std::string_view name) {
    const std::size_t dot = name.find('.');
    if (dot == std::string_view::npos) {
        return {name, std::nullopt};
    }
    return {name.substr(0, dot), name.substr(dot + 1)};
}

// A block number as the format writes it: decimal without leading zeros, at most four digits.
bool block_number(std::string_view text) {
    return !text.empty() && text.size() <= 4 && (text.size() == 1 || text.front() != '0') &&
           std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
}

// The native name of the Diffusers transformer tensor `name`, its prefix included, or nullopt for
// a name the rules give none.
std::optional<std::string> native_name(std::string_view name) {
    const auto [head, after_head] = first_part(name);
    const Renamed* module = lookup(kGlobals, head);
    if (module == nullptr) {
        return std::nullopt;
    }
    std::string native = std::string(kTransformerPrefix) + std::string(module->native);
    std::optional<std::string_view> rest = after_head;
    if (module->part == Part::blocks) {
        if (!rest) {
            return std::nullopt;
        }
        const auto [number, after_number] = first_part(*rest);
        if (!block_number(number) || !after_number) {
            return std::nullopt;
        }
        const auto [member, after_member] = first_part(*after_number);
        module = lookup(kBlockParts, member);
        if (module == nullptr) {
            return std::nullopt;
        }
        native += "." + std::string(number) + "." + std::string(module->native);
        rest = after_member;
    }
    const std::optional<std::string_view> renamed = parameter(module->part, rest);
    if (!renamed) {
        return std::nullopt;
    }
    if (!renamed->empty()) {
        native += "." + std::string(*renamed);
    }
    return native;
}

// A name `object` holds more than once, or nullptr: such an index reads one way here and another
// way elsewhere, so it is refused.
const std::string* repeated_name(const text::JsonValue& object) {
    std::set<std::string_view> names;
    for (const text::JsonValue::Member& member : object.members()) {
        if (!names.insert(member.first).second) {
            return &member.first;
        }
    }
    return nullptr;
}

// Whether `item` is one of `items`, by its address.
bool one_of(std::span<const TensorInfo> items, const TensorInfo& item) {
    const std::less<const TensorInfo*> before;
    return !items.empty() && !before(&item, &items.front()) && !before(&items.back(), &item);
}

// A shard's name as an index may give it: a .safetensors file in the folder itself.
bool shard_name(std::string_view name) {
    return name.size() > std::string_view(".safetensors").size() &&
           name.ends_with(".safetensors") && name.find('/') == std::string_view::npos &&
           name.find('\0') == std::string_view::npos;
}

}  // namespace

struct TransformerFiles::Impl {
    std::filesystem::path location;
    bool diffusers = false;
    std::vector<SafetensorsFile> shards;
    // A folder's: every tensor under its native name, shard by shard; where each shard's start,
    // with the count after the last; and each native name's place.
    std::vector<TensorInfo> tensors;
    std::vector<std::size_t> starts;
    std::map<std::string, std::size_t, std::less<>> index;
    std::map<std::string, std::string, std::less<>> metadata;  // a folder's: none

    // The index's weight_map, tensor to shard file name; empty without an index, when the folder
    // holds the single file. Fills `names` with the shards, in name order.
    std::map<std::string, std::string, std::less<>> read_index(std::vector<std::string>& names) {
        const std::filesystem::path path = location / kIndex;
        std::error_code error;
        std::map<std::string, std::string, std::less<>> placed;
        if (!std::filesystem::exists(path, error)) {
            require(std::filesystem::is_regular_file(location / kSingle, error),
                    location.string() + ": a Diffusers transformer folder holds " +
                        std::string(kIndex) + " or " + std::string(kSingle) +
                        ", and it has neither");
            names.emplace_back(kSingle);
            return placed;
        }
        const auto fail = [&](const std::string& message) {
            return Error(path.string() + ": " + message);
        };
        const auto bytes = read_whole_file(path, kMaxIndexBytes);
        if (!bytes) {
            throw fail("cannot read it: " + bytes.error().message());
        }
        text::JsonValue root;
        try {
            root = text::parse_json(std::as_bytes(std::span(*bytes)));
        } catch (const Error& problem) {
            throw fail("it is not valid JSON: " + std::string(problem.what()));
        }
        if (!root.is(text::JsonValue::Kind::object)) {
            throw fail("it is not a JSON object");
        }
        if (const std::string* name = repeated_name(root)) {
            throw fail("it names " + *name + " twice");
        }
        const text::JsonValue* map = root.find("weight_map");
        if (map == nullptr || !map->is(text::JsonValue::Kind::object)) {
            throw fail("its weight_map is not a JSON object");
        }
        if (const std::string* name = repeated_name(*map)) {
            throw fail("its weight_map names tensor " + *name + " twice");
        }
        std::set<std::string> shards;
        for (const auto& [tensor, shard] : map->members()) {
            if (!shard.is(text::JsonValue::Kind::string) || !shard_name(shard.string())) {
                throw fail("its weight_map places tensor " + tensor +
                           " in something other than a .safetensors file of the folder");
            }
            shards.insert(shard.string());
            placed.emplace(tensor, shard.string());
        }
        if (placed.empty()) {
            throw fail("its weight_map places no tensor");
        }
        names.assign(shards.begin(), shards.end());
        return placed;
    }

    void open_folder() {
        diffusers = true;
        std::vector<std::string> names;
        const std::map<std::string, std::string, std::less<>> placed = read_index(names);
        std::error_code error;
        for (const std::string& name : names) {
            const std::filesystem::path path = location / name;
            require(std::filesystem::is_regular_file(path, error),
                    (location / kIndex).string() + ": it names shard " + name +
                        ", which the folder does not hold");
            shards.emplace_back(path);
        }
        // Every tensor's native name, refusing a name without one and a name two tensors share.
        for (std::size_t s = 0; s < shards.size(); ++s) {
            starts.push_back(tensors.size());
            for (const TensorInfo& entry : shards[s].tensors()) {
                const std::optional<std::string> native = native_name(entry.name);
                require(native.has_value(), shards[s].path().string() + ": tensor " + entry.name +
                                                " has no native LTX transformer name");
                const auto [at, added] = index.emplace(*native, tensors.size());
                if (!added) {
                    const TensorInfo& other = tensors[at->second];
                    throw Error(shards[s].path().string() + ": tensor " + entry.name +
                                " has the native name " + *native + ", as does tensor " +
                                in_shard(other).name + " of " +
                                shards[shard_of(other)].path().string());
                }
                TensorInfo renamed = entry;
                renamed.name = *native;
                tensors.push_back(std::move(renamed));
            }
        }
        starts.push_back(tensors.size());
        if (placed.empty()) {
            return;
        }
        // The index and the shards agree on where every tensor is.
        for (const auto& [tensor, shard] : placed) {
            const auto s = static_cast<std::size_t>(std::ranges::find(names, shard) -
                                                    names.begin());  // names holds every shard
            require(shards[s].find(tensor) != nullptr, shards[s].path().string() +
                                                           ": the index places tensor " + tensor +
                                                           " in it, and it does not hold it");
        }
        for (std::size_t s = 0; s < shards.size(); ++s) {
            for (const TensorInfo& entry : shards[s].tensors()) {
                const auto found = placed.find(entry.name);
                require(
                    found != placed.end() && found->second == names[s],
                    shards[s].path().string() + ": it holds tensor " + entry.name +
                        (found == placed.end() ? ", which the index does not name"
                                               : ", which the index places in " + found->second));
            }
        }
    }

    std::size_t position(const TensorInfo& tensor) const {
        require(one_of(tensors, tensor),
                location.string() + ": tensor " + tensor.name + " is not one of its own");
        return static_cast<std::size_t>(&tensor - tensors.data());
    }

    std::size_t shard_of(const TensorInfo& tensor) const {
        const std::size_t at = position(tensor);
        return static_cast<std::size_t>(std::ranges::upper_bound(starts, at) - starts.begin()) - 1;
    }

    const TensorInfo& in_shard(const TensorInfo& tensor) const {
        const std::size_t at = position(tensor);
        const std::size_t s = shard_of(tensor);
        return shards[s].tensors()[at - starts[s]];
    }
};

bool is_diffusers_transformer_folder(const std::filesystem::path& folder) {
    std::error_code error;
    return std::filesystem::is_directory(folder, error) &&
           (std::filesystem::is_regular_file(folder / kIndex, error) ||
            std::filesystem::is_regular_file(folder / kSingle, error));
}

TransformerFiles::TransformerFiles(const std::filesystem::path& location) {
    std::error_code error;
    if (!std::filesystem::is_directory(location, error)) {
        *this = TransformerFiles(SafetensorsFile(location));
        return;
    }
    auto impl = std::make_shared<Impl>();
    impl->location = location;
    impl->open_folder();
    impl_ = std::move(impl);
}

TransformerFiles::TransformerFiles(const SafetensorsFile& file) {
    auto impl = std::make_shared<Impl>();
    impl->location = file.path();
    impl->shards.push_back(file);
    impl_ = std::move(impl);
}

const std::filesystem::path& TransformerFiles::location() const noexcept { return impl_->location; }

bool TransformerFiles::diffusers() const noexcept { return impl_->diffusers; }

std::span<const SafetensorsFile> TransformerFiles::shards() const noexcept { return impl_->shards; }

std::span<const TensorInfo> TransformerFiles::tensors() const noexcept {
    return impl_->diffusers ? std::span<const TensorInfo>(impl_->tensors)
                            : impl_->shards.front().tensors();
}

const TensorInfo* TransformerFiles::find(std::string_view name) const {
    if (!impl_->diffusers) {
        return impl_->shards.front().find(name);
    }
    const auto found = impl_->index.find(name);
    return found == impl_->index.end() ? nullptr : &impl_->tensors[found->second];
}

const TensorInfo& TransformerFiles::tensor(std::string_view name) const {
    if (!impl_->diffusers) {
        return impl_->shards.front().tensor(name);
    }
    const TensorInfo* found = find(name);
    require(found != nullptr, impl_->location.string() + ": it has no tensor " + std::string(name));
    return *found;
}

const std::map<std::string, std::string, std::less<>>& TransformerFiles::metadata() const noexcept {
    return impl_->diffusers ? impl_->metadata : impl_->shards.front().metadata();
}

std::size_t TransformerFiles::shard_of(const TensorInfo& tensor) const {
    return impl_->diffusers ? impl_->shard_of(tensor) : 0;
}

const TensorInfo& TransformerFiles::in_shard(const TensorInfo& tensor) const {
    return impl_->diffusers ? impl_->in_shard(tensor) : tensor;
}

const TensorInfo& TransformerFiles::native(std::size_t shard, const TensorInfo& entry) const {
    if (!impl_->diffusers) {
        return entry;
    }
    const Impl& impl = *impl_;
    require(shard < impl.shards.size(),
            impl.location.string() + ": it has no shard " + std::to_string(shard));
    const std::span<const TensorInfo> own = impl.shards[shard].tensors();
    require(one_of(own, entry), impl.shards[shard].path().string() + ": tensor " + entry.name +
                                    " is not one of its own");
    return impl.tensors[impl.starts[shard] + static_cast<std::size_t>(&entry - own.data())];
}

TransformerStage::TransformerStage(runtime::Gpu& gpu, const TransformerFiles& files,
                                   runtime::Residency residency)
    : gpu_(&gpu), files_(files), residency_(residency), stages_(files.shards().size()) {}

TransformerStage::~TransformerStage() = default;

void TransformerStage::read(const std::function<bool(const TensorInfo&)>& select) {
    start(select);
    finish();
}

void TransformerStage::start(const std::function<bool(const TensorInfo&)>& select) {
    const std::span<const SafetensorsFile> shards = files_.shards();
    for (std::size_t s = 0; s < shards.size(); ++s) {
        if (!stages_[s]) {
            stages_[s] = std::make_unique<layers::ScaledStage>(*gpu_, shards[s], residency_);
        }
        if (!files_.diffusers()) {
            stages_[s]->start(select);
            continue;
        }
        // Each of the shard's tensors is asked about under its native name.
        stages_[s]->start([&](const TensorInfo& entry) { return select(files_.native(s, entry)); });
    }
}

void TransformerStage::finish() {
    // Every shard's reads end before any failure is reported.
    std::exception_ptr failure;
    for (const std::unique_ptr<layers::ScaledStage>& stage : stages_) {
        if (!stage) {
            continue;
        }
        try {
            stage->finish();
        } catch (...) {
            if (!failure) {
                failure = std::current_exception();
            }
        }
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    // A shard that staged nothing gives its storage back, so the stages hold about one read.
    if (files_.diffusers()) {
        for (std::unique_ptr<layers::ScaledStage>& stage : stages_) {
            if (stage && stage->staged_bytes() == 0) {
                stage.reset();
            }
        }
    }
}

TensorView TransformerStage::view(std::string_view name) const {
    if (!files_.diffusers()) {
        require(stages_.front() != nullptr, files_.location().string() + ": tensor " +
                                                std::string(name) +
                                                " is not in the stage's last read");
        return stages_.front()->view(name);
    }
    const TensorInfo& tensor = files_.tensor(name);
    const std::unique_ptr<layers::ScaledStage>& stage = stages_[files_.shard_of(tensor)];
    require(stage != nullptr, files_.location().string() + ": tensor " + std::string(name) +
                                  " is not in the stage's last read");
    return stage->view(files_.in_shard(tensor).name);
}

std::optional<runtime::ScaledTensor> TransformerStage::scaled(std::string_view name) const {
    if (!files_.diffusers()) {
        return stages_.front() ? stages_.front()->scaled(name) : std::nullopt;
    }
    const TensorInfo* tensor = files_.find(name);
    if (tensor == nullptr) {
        return std::nullopt;
    }
    const std::unique_ptr<layers::ScaledStage>& stage = stages_[files_.shard_of(*tensor)];
    return stage ? stage->scaled(files_.in_shard(*tensor).name) : std::nullopt;
}

std::size_t TransformerStage::staged_bytes() const noexcept {
    std::size_t total = 0;
    for (const std::unique_ptr<layers::ScaledStage>& stage : stages_) {
        total += stage ? stage->staged_bytes() : 0;
    }
    return total;
}

}  // namespace kinomtl::ltx2
