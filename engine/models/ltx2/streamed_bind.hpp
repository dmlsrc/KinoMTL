// A transformer's blocks bound through its forwards instead of before them. The weights come with
// BlockBind::later or BlockBind::every_forward, their globals bound; then, as the forward's block
// hook, the streamed bind reads block b's tensors from the disk into one of two stages while the
// GPU runs block b - 1, and submits block b's rearrangement and any adapter fusion before its
// compute command buffer. The factor read starts before the base read and is checked before the
// overlay is constructed. The queue's order supplies the GPU dependencies. Both plain and adapted
// binding use one preparation submission per block, and adapted binding adds a separate fusion
// submission.
//
// With BlockBind::later each block binds once, through the first forward, and stays: the two
// stages hold two blocks' tensors beside that forward's activations, where a bind before it holds
// one stage before them, and go once every block is bound. With BlockBind::every_forward, the
// streamed transformer, every block binds in every forward into the weights' one block's storage,
// and once a forward's last block is committed, block 0's tensors are read for the next: the
// transformer holds its global weights, one block and the two stages at a time.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "engine/models/ltx2/transformer.hpp"
#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "engine/runtime/gpu.hpp"

namespace kinomtl::ltx2 {

// Where the CPU's time went, over every block bound.
struct StreamedBindReport {
    double read_seconds = 0.0;  // reading blocks' tensors into the stages
    double wait_seconds = 0.0;  // waiting for the GPU to finish with a stage before reusing it
    // Building each block's storage, encoding the GPU work that converts its tensors into it or
    // registering writers in its place, and committing that work.
    double bind_seconds = 0.0;
    // Planning and submitting factor I/O, then waiting and constructing the overlay. Excludes
    // the intervening base read, which overlaps the asynchronous I/O.
    double adapter_prepare_seconds = 0.0;
    double adapter_encode_seconds = 0.0;
    std::size_t staged_bytes = 0;
    int blocks_bound = 0;
};

class StreamedBind final : public BlockHook {
   public:
    // Binds the blocks of `weights`, made with BlockBind::later or BlockBind::every_forward from
    // `files`, through the forwards this hooks, reading each block from whichever of the files
    // hold it, and reads block 0's tensors now. `weights` must outlive this. Throws kinomtl::Error
    // when a block of `weights` is already bound.
    StreamedBind(runtime::Gpu& gpu, const TransformerFiles& files, TransformerWeights& weights);
    // A stage's buffer, like every runtime buffer, is freed once no GPU work can still read it.
    ~StreamedBind() override = default;
    StreamedBind(const StreamedBind&) = delete;
    StreamedBind& operator=(const StreamedBind&) = delete;

    // Binds `block` from its stage and submits preparation before its compute buffer opens.
    // Throws kinomtl::Error for any block but the next to bind. Once every block is bound to stay
    // it does nothing, so a later forward may keep the hook.
    void before_block(int block) override;
    // Reads the next block's tensors into the other stage while the GPU runs `block`: block 0's
    // after a streamed forward's last block.
    void after_commit(int block, std::uint64_t value) override;
    // Checks the adapter fusions of the forward, whose GPU work has completed; releases the stages
    // once every block is bound to stay.
    void after_forward() override;
    double host_seconds() const noexcept override {
        return report_.read_seconds + report_.bind_seconds + report_.adapter_prepare_seconds +
               report_.adapter_encode_seconds;
    }

    // Whether every block is bound to stay, which a streamed transformer never is.
    bool done() const noexcept;
    const StreamedBindReport& report() const noexcept { return report_; }

   private:
    // Reads block `block`'s tensors into the stage the last read did not use, once the GPU has
    // finished the commit that last read it.
    void read(int block);

    runtime::Gpu& gpu_;
    TransformerFiles files_;
    TransformerWeights& weights_;
    std::array<std::unique_ptr<TransformerStage>, 2> stages_;
    std::array<std::unique_ptr<AdapterWeights::Stage>, 2> adapted_;
    std::array<std::uint64_t, 2> pending_{};  // the commit that last read each stage, or 0
    int staged_ = -1;                         // the block the last read staged
    std::size_t staged_slot_ = 1;             // the stage it used
    int bound_ = -1;                          // the block bound last, until its commit
    StreamedBindReport report_;
};

}  // namespace kinomtl::ltx2
