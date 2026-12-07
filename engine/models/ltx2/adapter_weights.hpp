// Ordinary LTX adapters selected before binding and fused into one staged part at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/adapters/configuration.hpp"
#include "engine/adapters/fusion.hpp"
#include "engine/adapters/lora.hpp"
#include "engine/kernels/product.hpp"
#include "engine/models/ltx2/adapter_placement.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/runtime/file_read.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::ltx2 {

class AdapterWeights {
   public:
    // No GPU work. Each source is classified and placed against the transformer's tensors, by
    // their native names, before a factor is read. Zero-strength selections are ignored,
    // including missing files.
    AdapterWeights(const TransformerFiles& transformer, std::span<const StageAdapter> selections,
                   ModelGeneration generation, bool check_finite = true, std::stop_token stop = {});

    // Whether an update of these adapters lands on a feed-forward bias the transformer lacks in
    // the audio stream, or the video stream: every feed-forward layer of that stream then binds
    // with a bias, zeros where no update lands (added_bias).
    bool adds_ff_bias(bool audio) const noexcept { return audio ? audio_ff_bias_ : video_ff_bias_; }
    // The width of `key`, a bias the transformer lacks that these adapters bind, or none.
    std::optional<std::int64_t> added_bias(std::string_view key) const;

    // Reusable packed factors for one staged part. Start before reading its base tensors; finish
    // before constructing their overlay. Reuse only after the previous GPU consumers complete.
    class Factors {
       public:
        explicit Factors(runtime::Gpu& gpu);
        void start(const AdapterWeights& adapters,
                   const std::function<bool(std::string_view)>& select);
        void finish();
        adapters::LoraTerm weighted(const std::filesystem::path& path, std::size_t entry,
                                    double strength) const;
        // The difference or B bias `tensor` of the file at `path`, added at `scale` to a [rows,
        // columns] tensor, a vector as one row: as the product of an identity and the values,
        // which fusion adds exactly in F32 by the low-rank route, the smaller identity of
        // I @ D or D @ I.
        adapters::LoraTerm dense(const std::filesystem::path& path, const std::string& tensor,
                                 std::int64_t rows, std::int64_t columns, double scale) const;

       private:
        struct Pair {
            adapters::LoraEntry entry;
            runtime::DType down_dtype, up_dtype;
            std::size_t down_offset = 0, up_offset = 0;
        };
        struct Piece {
            runtime::DType dtype;
            std::size_t offset = 0;
        };
        runtime::Gpu* gpu_;
        runtime::FileRead read_;
        std::map<std::pair<std::filesystem::path, std::size_t>, Pair> pairs_;
        std::map<std::pair<std::filesystem::path, std::string>, Piece> pieces_;
        std::map<std::int64_t, runtime::Buffer> identities_;  // F32 [k, k], kept for later parts
        bool reading_ = false;
        std::stop_token stop_;
    };

    // An overlay on a staged source. Its buffers must live until commands using them complete.
    class Stage final : public runtime::TensorSource, public kernels::WeightPreparation {
       public:
        Stage(runtime::Gpu& gpu, const kernels::ProductKernels& kernels,
              const kernels::AdapterFusion& fusion, const runtime::TensorSource& source,
              const AdapterWeights& adapters, const std::function<bool(std::string_view)>& select,
              std::vector<runtime::Buffer> recycled = {}, bool direct = false,
              std::unique_ptr<Factors> factors = {});
        // In direct mode, view() returns the original tensors, and prepare() registers each
        // target's fusion into the storage its owner prepares: a linear's weight or bias, a norm's
        // weight, a table, or the keyframe embedding, a vector as its one-row matrix. Enqueue
        // encode() before any consumer submission. An F8 tensor is passed on as the source stages
        // it, with its scale (scaled()), and fused from it so.
        runtime::TensorView view(std::string_view name) const [[clang::lifetimebound]] override;
        std::optional<runtime::ScaledTensor> scaled(std::string_view name) const override;
        bool prepare(std::string_view label, const runtime::TensorView& original,
                     const kernels::WeightLayout& layout,
                     const runtime::TensorView& destination) override;
        bool pending() const noexcept;
        void encode(runtime::CommandBuffer& commands) const;
        // After encode(), each fusion's working matrix and widened factors, which only the encoded
        // GPU work reads; their storage goes once that work completes, not with the stage.
        void release_scratch() noexcept;
        // Only after commands consuming this stage have completed. A weight that is not finite
        // names its target and the adapters that reach it.
        void check() const;
        // After completion, transfer the output storage to the next occupant of this slot.
        std::vector<runtime::Buffer> take_results();
        std::unique_ptr<Factors> take_factors();

       private:
        // Each target with `sources`, the adapter files that reach it and their strengths, for
        // its failure message.
        struct Fused {
            adapters::LoraFusion weight;
            std::string sources;
            bool vector = false;  // fused as one row, viewed with the source's rank
        };
        struct Planned {
            runtime::TensorView base;
            float base_scale = 1.0f;  // an F8 base's
            std::vector<adapters::LoraTerm> terms;
            std::string sources;
        };
        struct Direct {
            std::string key;
            std::string sources;
            adapters::LoraFusion weight;
        };
        // A bias the transformer lacks, as zeros of its width.
        runtime::TensorView zero_bias(std::int64_t width) const [[clang::lifetimebound]];

        runtime::Gpu& gpu_;
        const kernels::ProductKernels& kernels_;
        const kernels::AdapterFusion& fusion_;
        const runtime::TensorSource& source_;
        const AdapterWeights& adapters_;
        bool check_finite_;
        std::stop_token stop_;
        std::unique_ptr<Factors> factors_;
        runtime::Buffer zeros_;  // F32, for the biases the transformer lacks (added_bias)
        std::map<std::string, Fused, std::less<>> fused_;
        std::map<std::string, Planned, std::less<>> planned_;
        std::vector<Direct> direct_;
    };

    const std::vector<AdapterReceipt>& receipts() const noexcept { return receipts_; }

   private:
    struct Source {
        adapters::LoraFile file;
        adapters::LoraConfiguration configuration;
        double strength;
    };
    struct Term {
        std::size_t source, entry;  // entry in the source's pairs, or its differences
        AdapterUpdate update = AdapterUpdate::pair;
    };
    std::vector<Source> sources_;
    std::map<std::string, std::vector<Term>> targets_;
    // The feed-forward biases the transformer lacks that these adapters bind, with their widths:
    // every one of a stream an update reaches.
    std::map<std::string, std::int64_t, std::less<>> added_biases_;
    bool video_ff_bias_ = false, audio_ff_bias_ = false;
    std::vector<AdapterReceipt> receipts_;
    bool check_finite_;
    std::stop_token stop_;
};

}  // namespace kinomtl::ltx2
