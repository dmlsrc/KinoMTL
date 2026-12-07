// The layer tap (GenerateRequest::layer_tap): a tape of what one denoise step's video projections
// read, block by block, for fitting an adapter to another transformer's outputs offline.
//
// Each block's taps, FP16 rows in this order: a1_in, the self-attention's normalized input, which
// its queries, keys, values and gate logits read; a1_out, the head-gated attention, which its
// output projection reads; a2_q, the text attention's normalized input, which its queries and gate
// logits read; a2_ctx, the modulated context, which its keys and values read; a2_out, as a1_out;
// ff_in, the feed-forward's normalized input; and ff_h, the GELU of its up projection, which its
// down projection reads. After the blocks, out_in, the output head's modulated rows, which its
// projection reads, under the block number the transformer's block count gives. Every tap but
// a2_ctx holds the same sampled video tokens, a2_ctx every context row.
//
// The directory gets rows.tsv, each sampled token by its slot; taps.tsv, each tap's block, name,
// rows, width, dtype (f2) and byte offset; taps.bin, the rows themselves in taps.tsv's order; and
// taps.done, the tape's bytes, once the step has completed.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "engine/models/ltx2/kernels/layer_tap.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl::ltx2 {

class LayerTap {
   public:
    // A tape of `rows` sampled video tokens into `directory`, which must exist and hold none of
    // the tape's files. Throws kinomtl::Error otherwise, or for fewer than one row.
    LayerTap(runtime::Gpu& gpu, std::filesystem::path directory, std::int64_t rows);
    LayerTap(const LayerTap&) = delete;
    LayerTap& operator=(const LayerTap&) = delete;

    // Starts the tape of a step of `video_tokens` video tokens, the first step begun; a later one
    // is not taped. Draws the sampled tokens, one from each of `rows` equal spans of the tokens,
    // the same for the same count, and writes rows.tsv. Throws kinomtl::Error for fewer tokens
    // than sampled rows.
    void begin_step(std::int64_t video_tokens);
    // Whether a step is being taped: begun and not finished.
    bool taping() const noexcept { return taping_; }
    // Whether the step's tape is complete.
    bool done() const noexcept { return done_; }

    // Encodes a copy of tap `name`'s rows into its buffer while a step is being taped, and does
    // nothing otherwise: the sampled tokens of `rows`, which must hold every video token, or with
    // `all_rows` every row. Throws kinomtl::Error for rows that are not FP16, too few rows, or a
    // tap given twice in one block.
    void tap(runtime::CommandBuffer& commands, std::string_view name, const runtime::Signal& rows,
             bool all_rows = false);
    // Once block `block`'s commands are committed with `value`: waits for them and appends the
    // taps they filled to the tape, under that block.
    void after_commit(int block, std::uint64_t value);
    // Ends the step's tape: closes taps.bin and taps.tsv and writes taps.done. Throws
    // kinomtl::Error when a file could not be written.
    void finish();

   private:
    struct Tap {
        std::string name;
        runtime::Buffer buffer;
        std::size_t capacity = 0;
        std::int64_t rows = 0;
        std::int64_t width = 0;
        bool filled = false;
    };

    runtime::Gpu& gpu_;
    LayerTapKernels kernels_;
    std::filesystem::path directory_;
    std::int64_t sample_ = 0;
    std::int64_t tokens_ = 0;
    runtime::Buffer sampled_;  // U32 [sample_]: each slot's token
    runtime::Buffer every_;    // U32 [every_count_]: 0, 1, 2, ...
    std::int64_t every_count_ = 0;
    std::vector<Tap> taps_;
    std::ofstream bin_;
    std::ofstream index_;
    std::uint64_t offset_ = 0;
    bool taping_ = false;
    bool done_ = false;
};

}  // namespace kinomtl::ltx2
