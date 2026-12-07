#include "engine/models/ltx2/layer_tap.hpp"

#include <algorithm>
#include <random>
#include <span>
#include <string>
#include <utility>

#include "kinomtl/error.hpp"

namespace kinomtl::ltx2 {

namespace {

using runtime::Buffer;
using runtime::DType;
using runtime::Residency;

constexpr Require require("layer tap: ");

constexpr std::string_view kFiles[] = {"rows.tsv", "taps.tsv", "taps.bin", "taps.done"};

// Refuses a directory that does not exist or already holds one of the tape's files.
void require_empty_tape(const std::filesystem::path& directory) {
    require(std::filesystem::is_directory(directory),
            "the tape's directory " + directory.string() + " does not exist");
    for (const std::string_view name : kFiles) {
        require(!std::filesystem::exists(directory / name),
                (directory / name).string() + " already exists: give the tape a new directory");
    }
}

Buffer index_buffer(runtime::Gpu& gpu, std::span<const std::uint32_t> rows,
                    std::string_view label) {
    Buffer buffer = runtime::shared_buffer(gpu, rows.size_bytes(), Residency::activations, label);
    buffer.bytes().copy_from(std::as_bytes(rows));
    return buffer;
}

}  // namespace

LayerTap::LayerTap(runtime::Gpu& gpu, std::filesystem::path directory, std::int64_t rows)
    : gpu_(gpu), kernels_(gpu), directory_(std::move(directory)), sample_(rows) {
    require(sample_ > 0, "a tape samples at least one token, not " + std::to_string(sample_));
    require_empty_tape(directory_);
}

void LayerTap::begin_step(std::int64_t video_tokens) {
    if (taping_ || done_) {
        return;
    }
    require(video_tokens >= sample_, "the step has " + std::to_string(video_tokens) +
                                         " video tokens, fewer than the " +
                                         std::to_string(sample_) + " the tape samples");
    require_empty_tape(directory_);
    tokens_ = video_tokens;
    // A token from each of sample_ equal spans, as the same count draws it again.
    std::mt19937 rng(0x4c415950u ^ static_cast<std::uint32_t>(video_tokens));
    std::vector<std::uint32_t> rows;
    rows.reserve(static_cast<std::size_t>(sample_));
    for (std::int64_t i = 0; i < sample_; ++i) {
        const std::int64_t first = i * video_tokens / sample_;
        const std::int64_t end = (i + 1) * video_tokens / sample_;
        rows.push_back(static_cast<std::uint32_t>(
            first + static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(end - first))));
    }
    sampled_ = index_buffer(gpu_, rows, "layer tap: sampled tokens");
    {
        std::ofstream file(directory_ / "rows.tsv");
        file << "slot\ttoken\n";
        for (std::size_t i = 0; i < rows.size(); ++i) {
            file << i << '\t' << rows[i] << '\n';
        }
        file.close();
        require(!file.fail(), "could not write " + (directory_ / "rows.tsv").string());
    }
    bin_.open(directory_ / "taps.bin", std::ios::binary);
    index_.open(directory_ / "taps.tsv");
    require(bin_.is_open() && index_.is_open(),
            "could not open the tape in " + directory_.string());
    index_ << "block\ttap\trows\twidth\tdtype\toffset\n";
    taping_ = true;
}

void LayerTap::tap(runtime::CommandBuffer& commands, std::string_view name,
                   const runtime::Signal& rows, bool all_rows) {
    if (!taping_) {
        return;
    }
    require(rows.dtype == DType::f16 && rows.address != 0 && rows.channels > 0,
            "tap " + std::string(name) + " must be FP16 rows, not " + rows.describe());
    require(all_rows || rows.length == tokens_,
            "tap " + std::string(name) + " has " + std::to_string(rows.length) +
                " rows, not the step's " + std::to_string(tokens_) + " video tokens");
    const std::int64_t count = all_rows ? rows.length : sample_;
    require(count > 0, "tap " + std::string(name) + " has no rows");
    if (all_rows && rows.length > every_count_) {
        std::vector<std::uint32_t> every(static_cast<std::size_t>(rows.length));
        for (std::size_t i = 0; i < every.size(); ++i) {
            every[i] = static_cast<std::uint32_t>(i);
        }
        every_ = index_buffer(gpu_, every, "layer tap: every row");
        every_count_ = rows.length;
    }
    auto found = std::ranges::find(taps_, name, &Tap::name);
    if (found == taps_.end()) {
        taps_.push_back(Tap{.name = std::string(name)});
        found = taps_.end() - 1;
    }
    Tap& t = *found;
    require(!t.filled, "tap " + t.name + " was given twice in one block");
    const auto bytes = static_cast<std::size_t>(count * rows.channels) * sizeof(std::uint16_t);
    if (t.capacity < bytes) {
        t.buffer =
            runtime::shared_buffer(gpu_, bytes, Residency::activations, "layer tap: " + t.name);
        t.capacity = bytes;
    }
    t.rows = count;
    t.width = rows.channels;
    encode_gather(kernels_, commands, rows.address, t.buffer.gpu_address(),
                  all_rows ? every_.gpu_address() : sampled_.gpu_address(), rows.channels, count);
    t.filled = true;
}

void LayerTap::after_commit(int block, std::uint64_t value) {
    if (!taping_) {
        return;
    }
    gpu_.wait(value);
    for (Tap& t : taps_) {
        if (!t.filled) {
            continue;
        }
        const auto bytes = static_cast<std::size_t>(t.rows * t.width) * sizeof(std::uint16_t);
        const std::span<const std::byte> data = t.buffer.bytes().read().first(bytes);
        bin_.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(bytes));
        index_ << block << '\t' << t.name << '\t' << t.rows << '\t' << t.width << "\tf2\t"
               << offset_ << '\n';
        offset_ += bytes;
        t.filled = false;
    }
    require(!bin_.fail() && !index_.fail(), "could not write the tape in " + directory_.string());
}

void LayerTap::finish() {
    if (!taping_) {
        return;
    }
    taping_ = false;
    done_ = true;
    bin_.close();
    index_.close();
    require(!bin_.fail() && !index_.fail(), "could not write the tape in " + directory_.string());
    std::ofstream done(directory_ / "taps.done");
    done << "bytes\t" << offset_ << '\n';
    done.close();
    require(!done.fail(), "could not write " + (directory_ / "taps.done").string());
}

}  // namespace kinomtl::ltx2
