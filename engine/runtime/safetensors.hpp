// Safetensors files: read through a shared read-only mapping, bound on the GPU through
// overlapping no-copy windows, and written for results.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/staged_file.hpp"

namespace kinomtl::runtime {

class FileRead;

struct TensorInfo {
    std::string name;
    DType dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t offset;  // of the first byte, from the start of the file
    std::uint64_t size;    // in bytes
};

// A safetensors file mapped shared and read-only. Opening it checks the whole header against the
// file and throws kinomtl::Error on the first problem: every tensor needs a known dtype, a shape
// whose byte size equals its range, and a range inside the file, and the ranges must tile the data
// section exactly. Nothing can change the file through the mapping; GPU writes into it are
// dropped. The pages the GPU reads stay the system's file cache rather than becoming copies of
// the process's own. Copies share one mapping.
class SafetensorsFile {
   public:
    explicit SafetensorsFile(const std::filesystem::path& path);

    const std::filesystem::path& path() const noexcept;
    std::uint64_t file_size() const noexcept;
    // The open file the mapping reads, for a reader that must see the same file after its path
    // names another. It stays open while any copy of this object lives.
    int descriptor() const noexcept;
    // In file order.
    std::span<const TensorInfo> tensors() const noexcept [[clang::lifetimebound]];
    // nullptr when the file has no tensor of that name.
    const TensorInfo* find(std::string_view name) const;
    // Throws kinomtl::Error when the file has no tensor of that name.
    const TensorInfo& tensor(std::string_view name) const [[clang::lifetimebound]];
    const std::map<std::string, std::string, std::less<>>& metadata() const noexcept
        [[clang::lifetimebound]];
    // The tensor's bytes, read through the mapping.
    std::span<const std::byte> bytes(const TensorInfo& tensor) const [[clang::lifetimebound]];

    struct Impl;

   private:
    friend class FileWindows;
    friend class FileStage;
    std::shared_ptr<const Impl> impl_;
};

// A safetensors file's bytes as Metal buffers, without a copy. One Metal buffer may span at most
// the device's longest buffer, which on a 64 GB M1 Max is shorter than a 39 GiB checkpoint, so the
// file is covered by windows of at most `max_window` bytes (the device limit when 0). Each after
// the first starts on the page of the first tensor the one before it does not hold whole, so
// windows overlap by at most the largest tensor, every tensor lies inside one window and binds by
// address at any offset, and a file never needs more windows than it has tensors. The mapping
// stays until the last window's buffer is released, after the GPU has finished with it.
class FileWindows {
   public:
    FileWindows(Gpu& gpu, const SafetensorsFile& file, Residency residency,
                std::size_t max_window = 0);
    // Windows over only the tensors `select` accepts, planned as above over each run of them that
    // is contiguous in the file: a component binds its own tensors without the rest of a
    // checkpoint becoming resident.
    FileWindows(Gpu& gpu, const SafetensorsFile& file, Residency residency,
                const std::function<bool(const TensorInfo&)>& select, std::size_t max_window = 0);

    // A dense view of the tensor with its GPU address in its window. Throws kinomtl::Error when
    // the tensor's first byte is not aligned to its element size, which GPU loads need.
    TensorView view(const TensorInfo& tensor) const [[clang::lifetimebound]];
    TensorView view(std::string_view name) const [[clang::lifetimebound]];

    std::size_t count() const noexcept { return windows_.size(); }
    // The window that holds `tensor`.
    std::size_t window_of(const TensorInfo& tensor) const;
    // The file bytes window `index` covers: [start, start + length).
    std::uint64_t window_start(std::size_t index) const { return windows_.at(index).start; }
    std::size_t window_length(std::size_t index) const { return windows_.at(index).length; }
    // The file bytes the windows map, each window's whole length.
    std::size_t mapped_bytes() const noexcept;

   private:
    struct Window {
        std::uint64_t start;
        std::size_t length;
        Buffer buffer;
    };
    SafetensorsFile file_;
    std::vector<Window> windows_;  // in order of their starts
};

// The first of `prefixes` under which `file` holds a tensor named the prefix and `key`, or "" for
// none: the prefix a component's tensors carry in the checkpoint at hand, such as "vae.decoder.".
std::string first_prefix(const SafetensorsFile& file,
                         std::initializer_list<std::string_view> prefixes, std::string_view key);

// The names of `file`'s tensors under `prefix` that `used` does not hold, in file order: what a
// component that read `used` would leave unread of its own.
std::vector<std::string> unused_tensors(const SafetensorsFile& file, std::string_view prefix,
                                        const std::set<std::string>& used);

// An F8 tensor as staged, F8_E4M3 or F8_E5M2, and the factor its values are multiplied by in FP32
// once decoded.
struct ScaledTensor {
    TensorView values;
    float scale = 1.0f;
};

// Where a component's tensors are staged for its weights to be read from: one file's stage, or a
// model's own stage over the shards of a checkpoint.
class TensorSource {
   public:
    virtual ~TensorSource() = default;

    // A dense view of the staged tensor `name`. Throws kinomtl::Error for one not staged.
    virtual TensorView view(std::string_view name) const [[clang::lifetimebound]] = 0;
    // The staged F8 tensor `name` with its scale, from a source that leaves its F8 tensors to
    // consumers that decode them as they read them; std::nullopt for any other tensor, or from a
    // source whose view() gives every tensor.
    virtual std::optional<ScaledTensor> scaled(std::string_view name) const {
        (void)name;
        return std::nullopt;
    }
};

// Selected tensors read through FileRead into one reusable shared buffer. Each contiguous run
// starts at its first tensor's page and occupies whole pages in the stage, preserving every
// tensor's alignment. A read replaces the preceding selection, so the caller must finish its GPU
// consumers before the next read starts. Storage grows when needed.
class FileStage : public TensorSource {
   public:
    FileStage(Gpu& gpu, const SafetensorsFile& file, Residency residency);
    FileStage(const FileStage&) = delete;
    FileStage& operator=(const FileStage&) = delete;
    ~FileStage() override;

    // Starts reading the tensors `select` accepts and returns while the reads run; finish()
    // waits for them, and nothing is viewed before it has.
    void start(const std::function<bool(const TensorInfo&)>& select);
    // Waits for the reads start() began. Throws kinomtl::Error when a read fails or ends early.
    void finish();
    // start() then finish().
    void read(const std::function<bool(const TensorInfo&)>& select);
    // A dense view of a tensor the last read staged. Throws kinomtl::Error for a tensor it did not
    // stage, or one whose first byte is not aligned to its element size.
    TensorView view(const TensorInfo& tensor) const [[clang::lifetimebound]];
    TensorView view(std::string_view name) const [[clang::lifetimebound]] override;
    // The bytes the last read staged, whole pages of each run.
    std::size_t staged_bytes() const noexcept { return staged_; }

   private:
    SafetensorsFile file_;
    std::unique_ptr<FileRead> read_;
    std::size_t staged_ = 0;
    std::vector<std::int64_t> placed_;  // each tensor's byte in the stage, in file order; -1: none
};

// Whether the tensor's first byte is aligned to its element size, as binding it in place on the
// GPU needs. Files from the reference writer always are; MLX writes headers without padding, so
// its files can hold tensors that are not.
bool is_aligned(const TensorInfo& tensor) noexcept;

// A copy of the tensor's bytes in a new shared buffer, for a tensor that cannot be bound in place.
Buffer copy_to_buffer(Gpu& gpu, const SafetensorsFile& file, const TensorInfo& tensor,
                      Residency residency);

// One tensor of a file on the GPU, as `view` holds it: bound in place, or copied when its first
// byte is not aligned to its type (is_aligned).
struct BoundTensor {
    BoundTensor(Gpu& gpu, const SafetensorsFile& file, const TensorInfo& tensor,
                Residency residency = Residency::activations);

    std::optional<FileWindows> windows;
    Buffer copy;
    TensorView view;
};

struct TensorData {
    std::string name;
    DType dtype;
    std::vector<std::int64_t> shape;
    std::span<const std::byte> bytes;
};

// Writes a new safetensors file, larger elements first so every tensor is aligned to its element
// size, through a SafetensorsWriter registered with `leftovers`. Throws kinomtl::Error if `path`
// already exists, which stays untouched, and removes what it wrote if writing fails.
void write_safetensors(const std::filesystem::path& path, Leftovers* leftovers,
                       std::span<const TensorData> tensors,
                       const std::map<std::string, std::string, std::less<>>& metadata = {});

// A new safetensors file written as its data arrives: the header first, then the tensors' bytes
// in order() and in pieces of any size. It is written beside `path` as a partial,
// NAME.partial-HEX, in sight, and renamed into place, never replacing anything, when finish() has
// checked that every byte arrived (kinomtl/staged_file.hpp); until then, and if anything fails,
// nothing exists at `path`.
class SafetensorsWriter {
   public:
    struct Entry {
        std::string name;
        DType dtype;
        std::vector<std::int64_t> shape;
    };

    SafetensorsWriter(const std::filesystem::path& path, Leftovers* leftovers,
                      std::span<const Entry> tensors,
                      const std::map<std::string, std::string, std::less<>>& metadata = {});
    SafetensorsWriter(const SafetensorsWriter&) = delete;
    SafetensorsWriter& operator=(const SafetensorsWriter&) = delete;
    // Removes the partial file unless finish() succeeded.
    ~SafetensorsWriter();

    // The order the tensors' bytes are written in: larger elements first.
    const std::vector<Entry>& order() const noexcept { return order_; }
    void write(std::span<const std::byte> bytes);
    void finish();

   private:
    std::filesystem::path path_;
    std::optional<StagedFile> staged_;
    std::vector<Entry> order_;
    int fd_ = -1;
    std::uint64_t expected_ = 0;
    std::uint64_t written_ = 0;
    bool finished_ = false;
};

}  // namespace kinomtl::runtime
