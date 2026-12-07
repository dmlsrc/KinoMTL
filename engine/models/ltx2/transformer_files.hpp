// LTX's transformer as its tensors by their native names, model.diffusion_model.*, wherever they
// are: a native checkpoint file, read exactly as the file holds it, or a Diffusers transformer
// folder, whose shards hold the same transformer under Diffusers' names, some of its tensors in
// another dtype.
//
// A Diffusers folder is a directory holding diffusion_pytorch_model.safetensors.index.json, whose
// weight_map places each tensor in one of its shards, or, without an index, the one file
// diffusion_pytorch_model.safetensors. Its names follow Diffusers' rules for the LTX-2 transformer:
// ten global modules and four block parts are renamed (proj_in for patchify_proj, time_embed for
// adaln_single, norm_q for q_norm, video_a2v_cross_attn_scale_shift_table for
// scale_shift_table_a2v_ca_video, and the rest of that kind), every other name is the native one
// without the prefix, and the text connectors are not there. Every tensor of the folder must have
// a native name by these rules, and two must not share one; the index and the shards must agree
// on where each tensor is. A folder may hold BF16 where a native file holds F32, as Diffusers
// saves the modulation tables: the bind converts every tensor into its own storage's type on the
// GPU, and BF16 to F32 is exact, so such a folder binds the bits of a native file whose tables
// are those values widened.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/layers/scaled_stage.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

// The start of every native transformer tensor's name.
inline constexpr std::string_view kTransformerPrefix = "model.diffusion_model.";
// A Diffusers transformer folder's index, and its one file when it has no index.
inline constexpr std::string_view kDiffusersIndex =
    "diffusion_pytorch_model.safetensors.index.json";
inline constexpr std::string_view kDiffusersSingle = "diffusion_pytorch_model.safetensors";

// Whether `folder` is a directory that holds a Diffusers transformer folder's index or its one
// file, as TransformerFiles opens one; what they hold is checked when it is opened.
bool is_diffusers_transformer_folder(const std::filesystem::path& folder);

class TransformerFiles {
   public:
    // Opens `location`: a Diffusers transformer folder when it is a directory, otherwise a native
    // checkpoint file. Throws kinomtl::Error for a file that is not a safetensors file, a folder
    // with neither an index nor diffusion_pytorch_model.safetensors, an index that is not a
    // weight_map of tensor names to shard file names in the folder, a shard it names that is
    // missing or not a safetensors file, a tensor the index places in a shard that does not hold
    // it or that a shard holds and the index places elsewhere or nowhere, a tensor without a
    // native name, and two tensors with one; each message names the tensor and its file.
    explicit TransformerFiles(const std::filesystem::path& location);
    // The native checkpoint `file`, already open: its tensors, names and bytes as it holds them,
    // nothing indexed or copied. Implicit, since a native file is a transformer's files as it is.
    TransformerFiles(const runtime::SafetensorsFile& file);

    // The file or folder it was opened from.
    const std::filesystem::path& location() const noexcept;
    // Whether it is a Diffusers folder rather than a native file.
    bool diffusers() const noexcept;
    // The files that hold the tensors: the native file alone, or the folder's shards in the
    // index's name order.
    std::span<const runtime::SafetensorsFile> shards() const noexcept [[clang::lifetimebound]];
    // Every tensor under its native name, shard by shard in file order; dtype, shape, offset and
    // size are its shard's.
    std::span<const runtime::TensorInfo> tensors() const noexcept [[clang::lifetimebound]];
    // The tensor of native name `name`, or nullptr when none has it.
    const runtime::TensorInfo* find(std::string_view name) const;
    // Throws kinomtl::Error, naming the location, when none has it.
    const runtime::TensorInfo& tensor(std::string_view name) const [[clang::lifetimebound]];
    // A native file's header metadata; a folder has none of its own, so it is empty.
    const std::map<std::string, std::string, std::less<>>& metadata() const noexcept
        [[clang::lifetimebound]];

    // The shard that holds `tensor`, one of tensors(), and its entry there, under the shard's own
    // name.
    std::size_t shard_of(const runtime::TensorInfo& tensor) const;
    const runtime::TensorInfo& in_shard(const runtime::TensorInfo& tensor) const
        [[clang::lifetimebound]];
    // The native entry of `entry`, one of shard `shard`'s own tensors.
    const runtime::TensorInfo& native(std::size_t shard, const runtime::TensorInfo& entry) const
        [[clang::lifetimebound]];

    struct Impl;

   private:
    std::shared_ptr<const Impl> impl_;
};

// Tensors of a transformer's files staged for the GPU by their native names: a ScaledStage over
// each shard that holds some of a read's tensors, read together. A native file's is one stage over
// the file, read as a ScaledStage over it alone reads it. As with a FileStage, a read replaces the
// one before, so the caller finishes its GPU consumers first; a shard none of a read's tensors are
// in gives its stage's storage back.
class TransformerStage final : public runtime::TensorSource {
   public:
    TransformerStage(runtime::Gpu& gpu, const TransformerFiles& files,
                     runtime::Residency residency);
    ~TransformerStage() override;
    TransformerStage(const TransformerStage&) = delete;
    TransformerStage& operator=(const TransformerStage&) = delete;

    // Starts reading the tensors `select` accepts, each asked about under its native name, and
    // returns while the reads run; finish() waits for them, and nothing is viewed before it has.
    void start(const std::function<bool(const runtime::TensorInfo&)>& select);
    // Waits for every shard's reads and checks their F8 scales (ScaledStage::finish). Throws
    // kinomtl::Error for the first that failed, once every read has ended.
    void finish();
    // start() then finish().
    void read(const std::function<bool(const runtime::TensorInfo&)>& select);
    // A dense view of the staged tensor of native name `name`. Throws kinomtl::Error for one
    // the files do not have, naming their location, one the last read did not stage, and an F8
    // one, which scaled() gives.
    runtime::TensorView view(std::string_view name) const [[clang::lifetimebound]] override;
    std::optional<runtime::ScaledTensor> scaled(std::string_view name) const override;
    // The bytes the last read staged, over every shard.
    std::size_t staged_bytes() const noexcept;

   private:
    runtime::Gpu* gpu_;
    TransformerFiles files_;
    runtime::Residency residency_;
    std::vector<std::unique_ptr<layers::ScaledStage>> stages_;  // by shard; null where none
};

}  // namespace kinomtl::ltx2
