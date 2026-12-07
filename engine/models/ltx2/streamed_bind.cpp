#include "engine/models/ltx2/streamed_bind.hpp"

#include <string>
#include <string_view>

#include "engine/runtime/clock.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Clock;
using runtime::seconds_since;

constexpr Require require;

}  // namespace

StreamedBind::StreamedBind(runtime::Gpu& gpu, const TransformerFiles& files,
                           TransformerWeights& weights)
    : gpu_(gpu), files_(files), weights_(weights) {
    require(weights_.bound_blocks() == 0, "a streamed bind binds every block, and " +
                                              std::to_string(weights_.bound_blocks()) +
                                              " are bound already");
    if (!done()) {
        read(0);
    }
}

bool StreamedBind::done() const noexcept {
    return !weights_.streams() && weights_.bound_blocks() == weights_.config().blocks;
}

void StreamedBind::before_block(int block) {
    if (done()) {
        return;
    }
    require(block == weights_.next_block(), "the streamed bind binds block " +
                                                std::to_string(weights_.next_block()) +
                                                " next, not block " + std::to_string(block));
    require(staged_ == block, "prepare the next block after committing the previous one");
    const auto start = Clock::now();
    const std::size_t slot = staged_slot_;
    auto commands = gpu_.begin("bind transformer block");
    weights_.bind_block(commands,
                        adapted_[slot] ? *adapted_[slot]
                                       : static_cast<const runtime::TensorSource&>(*stages_[slot]),
                        adapted_[slot].get());
    gpu_.commit(commands);
    bound_ = block;
    ++report_.blocks_bound;
    report_.bind_seconds += seconds_since(start);
    if (adapted_[slot] && adapted_[slot]->pending()) {
        const auto encode_start = Clock::now();
        auto fusion = gpu_.begin("adapter fusion");
        adapted_[slot]->encode(fusion);
        // Queue order makes both ordinary preparation and fusion visible to the following
        // block. Its normal slot-reuse wait covers source tensors, factors, and GPU status.
        gpu_.commit(fusion);
        // The fusion's scratch, read only by the work just committed, goes when that completes
        // rather than two blocks later with the slot.
        adapted_[slot]->release_scratch();
        report_.adapter_encode_seconds += seconds_since(encode_start);
    }
}

void StreamedBind::after_commit(int block, std::uint64_t value) {
    // Only the commit of the block bound last follows its stage's preparation. A block of a
    // forward after every block is bound to stay has no staged weights to retain.
    if (block != bound_) {
        return;
    }
    bound_ = -1;
    pending_[staged_slot_] = value;
    if (block + 1 < weights_.config().blocks) {
        read(block + 1);
    } else if (weights_.streams()) {
        read(0);
    }
}

void StreamedBind::after_forward() {
    // A stage's fusions were all encoded and, the forward's work done, have completed; a stage
    // read for the next forward has none yet.
    for (const auto& stage : adapted_) {
        if (stage) stage->check();
    }
    if (done()) {
        adapted_ = {};
        stages_ = {};
        pending_ = {};
        staged_ = -1;
    }
}

void StreamedBind::read(int block) {
    const std::size_t slot = 1 - staged_slot_;
    // The GPU may still be rearranging the block this stage holds: the read must not replace it
    // before that commit has finished.
    if (pending_[slot] != 0) {
        const auto start = Clock::now();
        gpu_.wait(pending_[slot]);
        report_.wait_seconds += seconds_since(start);
        pending_[slot] = 0;
    }
    if (!stages_[slot]) {
        stages_[slot] =
            std::make_unique<TransformerStage>(gpu_, files_, runtime::Residency::activations);
    }
    if (adapted_[slot]) adapted_[slot]->check();
    auto recycled =
        adapted_[slot] ? adapted_[slot]->take_results() : std::vector<runtime::Buffer>{};
    auto factors = adapted_[slot] ? adapted_[slot]->take_factors() : nullptr;
    adapted_[slot].reset();
    // The block's tensors the weights read: without the audio branch, none of its.
    const std::string prefix = weights_.config().block_prefix(block);
    const auto select = [&](std::string_view name) {
        return name.starts_with(prefix) && weights_.reads(name);
    };
    const auto factor_start = Clock::now();
    factors = weights_.start_adapter_factors(select, std::move(factors));
    report_.adapter_prepare_seconds += seconds_since(factor_start);
    const auto start = Clock::now();
    stages_[slot]->start([&](const runtime::TensorInfo& t) { return select(t.name); });
    report_.read_seconds += seconds_since(start);
    // While the block's tensors are read, its storage, from those of the block the other stage
    // still holds, for weights that keep every block; the bind then only points it at its own.
    if (staged_ >= 0) {
        const auto build_start = Clock::now();
        // Through the block's adapter overlay when it has one: in direct mode it gives the staged
        // tensors, and a bias the transformer lacks that the adapters bind as zeros.
        weights_.build_ahead(adapted_[staged_slot_] ? *adapted_[staged_slot_]
                                                    : static_cast<const runtime::TensorSource&>(
                                                          *stages_[staged_slot_]),
                             staged_);
        report_.bind_seconds += seconds_since(build_start);
    }
    const auto finish_start = Clock::now();
    stages_[slot]->finish();
    report_.read_seconds += seconds_since(finish_start);
    report_.staged_bytes += stages_[slot]->staged_bytes();
    const auto fuse_start = Clock::now();
    adapted_[slot] =
        weights_.adapt_stage(*stages_[slot], select, std::move(recycled), std::move(factors));
    report_.adapter_prepare_seconds += seconds_since(fuse_start);
    staged_ = block;
    staged_slot_ = slot;
}

}  // namespace kinomtl::ltx2
