#include "engine/runtime/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "engine/runtime/file_read.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"

namespace kinomtl::runtime {

namespace {

// The format's own limit on the JSON header.
constexpr std::uint64_t kMaxHeaderBytes = 100'000'000;

std::uint64_t page_size() { return static_cast<std::uint64_t>(getpagesize()); }

std::uint64_t round_up(std::uint64_t value, std::uint64_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

std::string errno_text(int error) { return std::generic_category().message(error); }

// A name `object` holds more than once, or nullptr. Readers disagree on which of two members with
// one name counts: Foundation's parser keeps the first, Python's, MLX's and the Rust crate's
// tensor table the last, and the Rust crate refuses a tensor entry naming a field twice. A header
// read one way here and another way elsewhere is refused instead.
const std::string* repeated_name(const text::JsonValue& object) {
    std::set<std::string_view> names;
    for (const text::JsonValue::Member& member : object.members()) {
        if (!names.insert(member.first).second) {
            return &member.first;
        }
    }
    return nullptr;
}

// A non-negative JSON integer within 64 bits; nullopt for anything else, a boolean or a real such
// as 1.0 or 1e3 included.
std::optional<std::uint64_t> json_uint64(const text::JsonValue& value) {
    if (!value.is(text::JsonValue::Kind::integer)) {
        return std::nullopt;
    }
    const __int128 wide = value.wide_integer();
    if (wide < 0 || wide > __int128{std::numeric_limits<std::uint64_t>::max()}) {
        return std::nullopt;
    }
    return static_cast<std::uint64_t>(wide);
}

}  // namespace

struct SafetensorsFile::Impl {
    std::filesystem::path path;
    int fd = -1;
    void* base = MAP_FAILED;
    std::span<const std::byte> storage;
    std::uint64_t mapped_length = 0;
    std::uint64_t file_size = 0;
    std::vector<TensorInfo> tensors;  // in file order
    std::map<std::string, std::size_t, std::less<>> index;
    std::map<std::string, std::string, std::less<>> metadata;
    std::uint64_t largest = 0;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    ~Impl() {
        if (base != MAP_FAILED) {
            munmap(base, mapped_length);
        }
        if (fd >= 0) {
            close(fd);
        }
    }

    // Parses and checks the JSON header; returns the first problem, or an empty string.
    std::string parse_header(std::span<const std::byte> header) {
        const std::uint64_t header_length = header.size();
        const std::uint64_t data_start = 8 + header_length;
        const std::uint64_t data_length = file_size - data_start;
        text::JsonValue root;
        try {
            root = text::parse_json(header);
        } catch (const Error& error) {
            return "its header is not valid JSON: " + std::string(error.what());
        }
        if (!root.is(text::JsonValue::Kind::object)) {
            return "its header is not a JSON object";
        }
        if (const std::string* name = repeated_name(root)) {
            return "its header names " + *name + " twice";
        }
        for (const auto& [name, entry] : root.members()) {
            if (name.find('\0') != std::string::npos) {
                return "a tensor name in its header holds a NUL character";
            }
            if (name == "__metadata__") {
                // MLX writes null when a file has no metadata.
                if (entry.is(text::JsonValue::Kind::null)) {
                    continue;
                }
                if (!entry.is(text::JsonValue::Kind::object)) {
                    return "its __metadata__ is not a JSON object";
                }
                if (const std::string* key = repeated_name(entry)) {
                    return "its __metadata__ names " + *key + " twice";
                }
                for (const auto& [key, value] : entry.members()) {
                    if (!value.is(text::JsonValue::Kind::string)) {
                        return "its __metadata__ value for " + key + " is not a string";
                    }
                    metadata.emplace(key, value.string());
                }
                continue;
            }
            const std::string where = "tensor " + name + ": ";
            if (!entry.is(text::JsonValue::Kind::object)) {
                return where + "its entry is not a JSON object";
            }
            if (const std::string* field = repeated_name(entry)) {
                return where + "its entry names " + *field + " twice";
            }
            const text::JsonValue* dtype_value = entry.find("dtype");
            const text::JsonValue* shape_value = entry.find("shape");
            const text::JsonValue* offsets_value = entry.find("data_offsets");
            if (dtype_value == nullptr || !dtype_value->is(text::JsonValue::Kind::string)) {
                return where + "its dtype is not a string";
            }
            const std::optional<DType> dtype = dtype_from_name(dtype_value->string());
            if (!dtype) {
                return where + "its dtype " + dtype_value->string() + " is not supported";
            }
            if (shape_value == nullptr || !shape_value->is(text::JsonValue::Kind::array)) {
                return where + "its shape is not an array";
            }
            std::vector<std::int64_t> shape;
            std::uint64_t elements = 1;
            for (const text::JsonValue& extent_value : shape_value->array()) {
                const std::optional<std::uint64_t> extent = json_uint64(extent_value);
                if (!extent || *extent > std::uint64_t{std::numeric_limits<std::int64_t>::max()}) {
                    return where + "its shape holds something other than a non-negative integer";
                }
                if (__builtin_mul_overflow(elements, *extent, &elements)) {
                    return where + "its element count overflows 64 bits";
                }
                shape.push_back(static_cast<std::int64_t>(*extent));
            }
            std::uint64_t size = 0;
            if (__builtin_mul_overflow(elements, std::uint64_t{dtype_size(*dtype)}, &size)) {
                return where + "its byte count overflows 64 bits";
            }
            if (offsets_value == nullptr || !offsets_value->is(text::JsonValue::Kind::array) ||
                offsets_value->array().size() != 2) {
                return where + "its data_offsets are not a pair";
            }
            const std::optional<std::uint64_t> begin = json_uint64(offsets_value->array()[0]);
            const std::optional<std::uint64_t> end = json_uint64(offsets_value->array()[1]);
            if (!begin || !end || *begin > *end) {
                return where + "its data_offsets are not two non-negative integers in order";
            }
            if (*end > data_length) {
                return where + "its data ends at byte " + std::to_string(*end) +
                       " of a data section of " + std::to_string(data_length) + " bytes";
            }
            if (*end - *begin != size) {
                return where + "its range holds " + std::to_string(*end - *begin) +
                       " bytes, but its dtype and shape need " + std::to_string(size);
            }
            tensors.push_back({name, *dtype, std::move(shape), data_start + *begin, size});
        }

        std::sort(tensors.begin(), tensors.end(), [](const TensorInfo& a, const TensorInfo& b) {
            return a.offset != b.offset ? a.offset < b.offset : a.size < b.size;
        });
        std::uint64_t expected = data_start;
        for (std::size_t position = 0; position < tensors.size(); ++position) {
            const TensorInfo& tensor = tensors[position];
            if (tensor.offset != expected) {
                return "its tensors do not tile the data section: " + tensor.name +
                       " starts at byte " + std::to_string(tensor.offset) + ", not " +
                       std::to_string(expected);
            }
            expected += tensor.size;
            largest = std::max(largest, tensor.size);
            index.emplace(tensor.name, position);  // unique: a repeated name was refused above
        }
        if (expected != file_size) {
            return "its tensors end at byte " + std::to_string(expected) + " of " +
                   std::to_string(file_size);
        }
        return {};
    }
};

SafetensorsFile::SafetensorsFile(const std::filesystem::path& path) {
    auto impl = std::make_shared<Impl>();
    impl->path = path;
    const auto fail = [&](const std::string& message) {
        return Error(path.string() + ": " + message);
    };

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw fail("cannot open it: " + errno_text(errno));
    }
    impl->fd = fd;
    struct stat status{};
    if (fstat(fd, &status) != 0) {
        throw fail("cannot read its size: " + errno_text(errno));
    }
    if (!S_ISREG(status.st_mode)) {
        throw fail("it is not a regular file");
    }
    impl->file_size = static_cast<std::uint64_t>(status.st_size);
    if (impl->file_size < 8) {
        throw fail("at " + std::to_string(impl->file_size) +
                   " bytes it is too short for a safetensors file");
    }
    impl->mapped_length = round_up(impl->file_size, page_size());
    // Shared, not private: wiring a window over a private mapping for the GPU copies every page
    // into anonymous memory that stays until the file is unmapped, a second checkpoint beside
    // the first that memory pressure can only compress. A shared mapping's pages stay file cache,
    // which pressure drops, and GPU writes into a read-only mapping are dropped either way.
    void* base = mmap(nullptr, impl->mapped_length, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        throw fail("cannot map it: " + errno_text(errno));
    }
    impl->base = base;
    // mmap returned mapped_length page-aligned bytes with PROT_READ. The Impl owns the mapping;
    // tensor and header ranges below are additionally limited to the actual file length.
#pragma clang unsafe_buffer_usage begin
    impl->storage = {static_cast<const std::byte*>(base),
                     static_cast<std::size_t>(impl->mapped_length)};
#pragma clang unsafe_buffer_usage end
    const auto bytes = impl->storage.first(static_cast<std::size_t>(impl->file_size));
    std::uint64_t header_length = 0;
    for (int i = 7; i >= 0; --i) {
        header_length = (header_length << 8) | std::to_integer<unsigned char>(bytes[i]);
    }
    if (header_length > kMaxHeaderBytes || header_length > impl->file_size - 8) {
        throw fail("its header length, " + std::to_string(header_length) +
                   " bytes, does not fit in the file or the format's 100,000,000-byte limit");
    }
    if (const std::string problem = impl->parse_header(bytes.subspan(8, header_length));
        !problem.empty()) {
        throw fail(problem);
    }
    impl_ = std::move(impl);
}

const std::filesystem::path& SafetensorsFile::path() const noexcept { return impl_->path; }

std::uint64_t SafetensorsFile::file_size() const noexcept { return impl_->file_size; }

int SafetensorsFile::descriptor() const noexcept { return impl_->fd; }

std::span<const TensorInfo> SafetensorsFile::tensors() const noexcept { return impl_->tensors; }

const TensorInfo* SafetensorsFile::find(std::string_view name) const {
    const auto found = impl_->index.find(name);
    return found == impl_->index.end() ? nullptr : &impl_->tensors[found->second];
}

const TensorInfo& SafetensorsFile::tensor(std::string_view name) const {
    const TensorInfo* info = find(name);
    if (info == nullptr) {
        throw Error(impl_->path.string() + ": it has no tensor " + std::string(name));
    }
    return *info;
}

const std::map<std::string, std::string, std::less<>>& SafetensorsFile::metadata() const noexcept {
    return impl_->metadata;
}

std::span<const std::byte> SafetensorsFile::bytes(const TensorInfo& tensor) const {
    if (tensor.offset > impl_->file_size || tensor.size > impl_->file_size - tensor.offset) {
        throw Error(impl_->path.string() + ": tensor " + tensor.name + " lies outside the file");
    }
    return impl_->storage.subspan(tensor.offset, tensor.size);
}

namespace {

// Windows of at most `limit` bytes over each run of selected tensors that is contiguous in the
// file. Each window after a run's first starts on the page of the first tensor the window before
// it does not hold whole, so consecutive windows overlap by at most the largest tensor, the window
// that starts last at or before a tensor holds it, and no run can need more windows than it has
// tensors, however its sizes are chosen.
std::vector<std::pair<std::uint64_t, std::uint64_t>> plan_windows(
    const SafetensorsFile::Impl& mapped, const std::vector<bool>& selected, std::uint64_t limit,
    std::uint64_t page) {
    std::uint64_t largest = 0;
    for (std::size_t index = 0; index < mapped.tensors.size(); ++index) {
        if (selected[index]) {
            largest = std::max(largest, mapped.tensors[index].size);
        }
    }
    // A tensor at most a page shorter than a window fits in one starting on its own page.
    if (round_up(largest, page) >= limit) {
        throw Error(mapped.path.string() + ": a tensor of " + std::to_string(largest) +
                    " bytes does not fit in one Metal buffer of at most " + std::to_string(limit) +
                    " bytes");
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> plan;
    std::size_t index = 0;
    while (index < mapped.tensors.size()) {
        if (!selected[index]) {
            ++index;
            continue;
        }
        std::size_t run_end = index;
        while (run_end < mapped.tensors.size() && selected[run_end]) {
            ++run_end;
        }
        const TensorInfo& last = mapped.tensors[run_end - 1];
        const std::uint64_t stop =
            std::min(round_up(last.offset + last.size, page), mapped.mapped_length);
        std::uint64_t start = mapped.tensors[index].offset / page * page;
        std::size_t next = index;  // the first tensor of the run no planned window holds yet
        for (;;) {
            const std::uint64_t end = std::min(start + limit, stop);
            while (next < run_end &&
                   mapped.tensors[next].offset + mapped.tensors[next].size <= end) {
                ++next;
            }
            plan.emplace_back(start, end - start);
            if (next == run_end) {
                break;
            }
            const std::uint64_t following = mapped.tensors[next].offset / page * page;
            if (following <= start) {
                throw Error(mapped.path.string() + ": no window can hold tensor " +
                            mapped.tensors[next].name);  // unreachable, given the check above
            }
            start = following;
        }
        index = run_end;
    }
    return plan;
}

}  // namespace

FileWindows::FileWindows(Gpu& gpu, const SafetensorsFile& file, Residency residency,
                         std::size_t max_window)
    : FileWindows(gpu, file, residency, [](const TensorInfo&) { return true; }, max_window) {}

FileWindows::FileWindows(Gpu& gpu, const SafetensorsFile& file, Residency residency,
                         const std::function<bool(const TensorInfo&)>& select,
                         std::size_t max_window)
    : file_(file) {
    const SafetensorsFile::Impl& mapped = *file_.impl_;
    const std::uint64_t page = page_size();
    std::uint64_t limit = gpu.max_buffer_length();
    if (max_window != 0) {
        limit = std::min<std::uint64_t>(limit, max_window);
    }
    limit = limit / page * page;
    if (limit == 0) {
        throw Error("a window over " + mapped.path.string() + " must hold at least one page");
    }
    std::vector<bool> selected(mapped.tensors.size());
    for (std::size_t index = 0; index < mapped.tensors.size(); ++index) {
        selected[index] = select(mapped.tensors[index]);
    }
    const auto plan = plan_windows(mapped, selected, limit, page);

    // The windows own the mapping between them: it is unmapped when the last one is released.
    const std::shared_ptr<const void> owner = file_.impl_;
    const std::string name = mapped.path.filename().string();
    for (const auto& [start, length] : plan) {
        const HostBytes bytes(mapped.storage.subspan(start, length));
        const std::string label =
            name + " [" + std::to_string(start) + ", " + std::to_string(start + length) + ")";
        windows_.push_back({start, static_cast<std::size_t>(length),
                            gpu.wrap_memory(bytes, owner, residency, label)});
    }
}

std::size_t FileWindows::mapped_bytes() const noexcept {
    std::size_t total = 0;
    for (const Window& window : windows_) {
        total += window.length;
    }
    return total;
}

std::string first_prefix(const SafetensorsFile& file,
                         std::initializer_list<std::string_view> prefixes, std::string_view key) {
    for (const std::string_view prefix : prefixes) {
        if (file.find(std::string(prefix) + key) != nullptr) {
            return std::string(prefix);
        }
    }
    return {};
}

std::vector<std::string> unused_tensors(const SafetensorsFile& file, std::string_view prefix,
                                        const std::set<std::string>& used) {
    std::vector<std::string> unused;
    for (const TensorInfo& tensor : file.tensors()) {
        if (tensor.name.starts_with(prefix) && !used.contains(tensor.name)) {
            unused.push_back(tensor.name);
        }
    }
    return unused;
}

std::size_t FileWindows::window_of(const TensorInfo& tensor) const {
    // The window that starts last at or before the tensor holds it, by the way the windows are
    // planned; the check below guards that.
    const auto after = std::upper_bound(
        windows_.begin(), windows_.end(), tensor.offset,
        [](std::uint64_t offset, const Window& window) { return offset < window.start; });
    const bool any = after != windows_.begin();
    const std::size_t index = any ? static_cast<std::size_t>(after - windows_.begin()) - 1 : 0;
    if (!any || tensor.offset < windows_[index].start || tensor.size > windows_[index].length ||
        tensor.offset - windows_[index].start > windows_[index].length - tensor.size) {
        throw Error(file_.path().string() + ": tensor " + tensor.name + " at byte " +
                    std::to_string(tensor.offset) + " lies in no window");
    }
    return index;
}

TensorView FileWindows::view(const TensorInfo& tensor) const {
    const Window& window = windows_[window_of(tensor)];
    if (!is_aligned(tensor)) {
        throw Error(file_.path().string() + ": tensor " + tensor.name + " starts at byte " +
                    std::to_string(tensor.offset) + ", which is not aligned to its " +
                    std::to_string(dtype_size(tensor.dtype)) +
                    "-byte elements; copy it with copy_to_buffer");
    }
    return TensorView::dense(tensor.dtype, tensor.shape,
                             window.buffer.gpu_address() + (tensor.offset - window.start),
                             HostBytes(file_.bytes(tensor)));
}

TensorView FileWindows::view(std::string_view name) const { return view(file_.tensor(name)); }

FileStage::FileStage(Gpu& gpu, const SafetensorsFile& file, Residency residency)
    : file_(file),
      read_(std::make_unique<FileRead>(gpu, residency)),
      placed_(file.tensors().size(), -1) {}

FileStage::~FileStage() = default;

void FileStage::read(const std::function<bool(const TensorInfo&)>& select) {
    start(select);
    finish();
}

void FileStage::finish() {
    try {
        read_->finish();
    } catch (...) {
        std::fill(placed_.begin(), placed_.end(), -1);
        staged_ = 0;
        throw;
    }
}

void FileStage::start(const std::function<bool(const TensorInfo&)>& select) {
    const SafetensorsFile::Impl& mapped = *file_.impl_;
    const std::uint64_t page = page_size();
    // The runs of selected tensors, each from its first tensor's page to its last one's end, and
    // where each lands in the stage: on a page, so every tensor keeps its alignment.
    std::vector<FileReadRange> ranges;
    staged_ = 0;
    std::fill(placed_.begin(), placed_.end(), -1);
    try {
        std::uint64_t total = 0;
        std::size_t index = 0;
        while (index < mapped.tensors.size()) {
            if (!select(mapped.tensors[index])) {
                ++index;
                continue;
            }
            const std::uint64_t start = mapped.tensors[index].offset / page * page;
            std::uint64_t end = start;
            for (; index < mapped.tensors.size() && select(mapped.tensors[index]); ++index) {
                const TensorInfo& tensor = mapped.tensors[index];
                placed_[index] = static_cast<std::int64_t>(total + (tensor.offset - start));
                end = tensor.offset + tensor.size;
            }
            if (end != start) {
                ranges.push_back({&file_, start, static_cast<std::size_t>(end - start),
                                  static_cast<std::size_t>(total)});
            }
            total += round_up(end - start, page);
        }
        read_->start(ranges, static_cast<std::size_t>(total));
        staged_ = static_cast<std::size_t>(total);
    } catch (...) {
        std::fill(placed_.begin(), placed_.end(), -1);
        throw;
    }
}

TensorView FileStage::view(const TensorInfo& tensor) const {
    const SafetensorsFile::Impl& mapped = *file_.impl_;
    const TensorInfo* found = file_.find(tensor.name);
    const auto index = found != nullptr ? static_cast<std::size_t>(found - mapped.tensors.data())
                                        : mapped.tensors.size();
    if (index >= mapped.tensors.size() || placed_[index] < 0) {
        throw Error(mapped.path.string() + ": tensor " + tensor.name +
                    " is not in the stage's last read");
    }
    if (tensor.dtype != found->dtype || tensor.shape != found->shape ||
        tensor.offset != found->offset || tensor.size != found->size) {
        throw Error(mapped.path.string() + ": tensor " + tensor.name +
                    " does not match the staged file's metadata");
    }
    if (!is_aligned(tensor)) {
        throw Error(mapped.path.string() + ": tensor " + tensor.name + " starts at byte " +
                    std::to_string(tensor.offset) + ", which is not aligned to its " +
                    std::to_string(dtype_size(tensor.dtype)) +
                    "-byte elements; copy it with copy_to_buffer");
    }
    const auto at = static_cast<std::uint64_t>(placed_[index]);
    const Buffer& buffer = read_->buffer();
    return TensorView::dense(tensor.dtype, tensor.shape, buffer.gpu_address() + at,
                             buffer.bytes().subspan(at, tensor.size));
}

TensorView FileStage::view(std::string_view name) const { return view(file_.tensor(name)); }

bool is_aligned(const TensorInfo& tensor) noexcept {
    return tensor.offset % dtype_size(tensor.dtype) == 0;
}

Buffer copy_to_buffer(Gpu& gpu, const SafetensorsFile& file, const TensorInfo& tensor,
                      Residency residency) {
    const std::span<const std::byte> bytes = file.bytes(tensor);
    if (bytes.empty()) {
        throw Error(file.path().string() + ": tensor " + tensor.name + " is empty");
    }
    Buffer buffer = gpu.new_buffer(bytes.size(), Storage::shared, residency, tensor.name);
    buffer.bytes().copy_from(bytes);
    return buffer;
}

BoundTensor::BoundTensor(Gpu& gpu, const SafetensorsFile& file, const TensorInfo& tensor,
                         Residency residency) {
    if (is_aligned(tensor)) {
        windows.emplace(gpu, file, residency,
                        [&](const TensorInfo& candidate) { return candidate.name == tensor.name; });
        view = windows->view(tensor);
    } else {
        copy = copy_to_buffer(gpu, file, tensor, residency);
        view = runtime::view(copy, tensor.dtype, tensor.shape);
    }
}

namespace {

std::string json_string(std::string_view text) {
    std::string quoted = "\"";
    for (const char c : text) {
        switch (c) {
            case '"':
                quoted += "\\\"";
                break;
            case '\\':
                quoted += "\\\\";
                break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    quoted += std::format("\\u{:04x}", static_cast<unsigned>(c));
                } else {
                    quoted += c;
                }
        }
    }
    quoted += '"';
    return quoted;
}

void write_all(int fd, std::span<const std::byte> bytes) {
    // macOS's write(2) refuses more than INT_MAX bytes in one call (EINVAL); one tile of 721
    // decoded frames at 1024x576 is 2.55 GB.
    constexpr std::size_t kMaxWrite = std::size_t{1} << 30;
    while (!bytes.empty()) {
        const auto part = bytes.first(std::min(bytes.size(), kMaxWrite));
        const ssize_t written = ::write(fd, part.data(), part.size());
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::system_error(errno, std::generic_category());
        }
        bytes = bytes.subspan(static_cast<std::size_t>(written));
    }
}

}  // namespace

SafetensorsWriter::SafetensorsWriter(
    const std::filesystem::path& path, Leftovers* leftovers, std::span<const Entry> tensors,
    const std::map<std::string, std::string, std::less<>>& metadata)
    : path_(path) {
    const auto fail = [&](const std::string& message) {
        return Error(path.string() + ": " + message);
    };
    std::set<std::string_view> names;
    for (const Entry& tensor : tensors) {
        if (tensor.name == "__metadata__" || !names.insert(tensor.name).second) {
            throw fail("tensor name " + tensor.name + " is reserved or repeated");
        }
        order_.push_back(tensor);
    }
    // Larger elements first, as the reference writer orders them, so each tensor is aligned to
    // its element size.
    std::stable_sort(order_.begin(), order_.end(), [](const Entry& a, const Entry& b) {
        const std::size_t a_size = dtype_size(a.dtype);
        const std::size_t b_size = dtype_size(b.dtype);
        return a_size != b_size ? a_size > b_size : a.name < b.name;
    });

    std::string header = "{";
    if (!metadata.empty()) {
        header += "\"__metadata__\":{";
        bool first = true;
        for (const auto& [key, value] : metadata) {
            header += (first ? "" : ",") + json_string(key) + ":" + json_string(value);
            first = false;
        }
        header += "}";
    }
    for (const Entry& tensor : order_) {
        const std::uint64_t size =
            TensorView::dense(tensor.dtype, tensor.shape, 0, nullptr).nbytes();
        if (header.size() > 1) {
            header += ",";
        }
        header += json_string(tensor.name) + ":{\"dtype\":\"" +
                  std::string(dtype_name(tensor.dtype)) + "\",\"shape\":[";
        for (std::size_t axis = 0; axis < tensor.shape.size(); ++axis) {
            header += (axis > 0 ? "," : "") + std::to_string(tensor.shape[axis]);
        }
        header += "],\"data_offsets\":[" + std::to_string(expected_) + "," +
                  std::to_string(expected_ + size) + "]}";
        expected_ += size;
    }
    header += "}";
    // Spaces after the JSON put the data section on an 8-byte boundary.
    header.append((8 - header.size() % 8) % 8, ' ');

    // The partial is made, and `path` checked, only once the tensors are known to be writable.
    staged_.emplace(path, leftovers);
    fd_ = ::open(staged_->temporary().c_str(), O_WRONLY | O_TRUNC | O_CLOEXEC);
    if (fd_ < 0) {
        throw fail("its partial file cannot be opened: " + errno_text(errno));
    }
    unsigned char length[8];
    std::uint64_t header_length = header.size();
    for (unsigned char& byte : length) {
        byte = static_cast<unsigned char>(header_length & 0xff);
        header_length >>= 8;
    }
    try {
        write_all(fd_, std::as_bytes(std::span(length)));
        write_all(fd_, std::as_bytes(std::span(header)));
    } catch (const std::system_error& error) {
        // No destructor runs for a constructor that throws: the file is closed here, and the
        // partial goes with staged_.
        close(std::exchange(fd_, -1));
        throw fail("writing it failed: " + std::string(error.what()));
    }
}

SafetensorsWriter::~SafetensorsWriter() {
    if (fd_ >= 0) {
        close(fd_);
    }
}

void SafetensorsWriter::write(std::span<const std::byte> bytes) {
    if (finished_ || fd_ < 0) {
        throw Error(path_.string() + ": written to after it was finished");
    }
    if (bytes.size() > expected_ - written_) {
        throw Error(path_.string() + ": " + std::to_string(written_ + bytes.size()) +
                    " bytes of tensor data, more than the header's " + std::to_string(expected_));
    }
    try {
        write_all(fd_, bytes);
    } catch (const std::system_error& error) {
        throw Error(path_.string() + ": writing it failed: " + std::string(error.what()));
    }
    written_ += bytes.size();
}

void SafetensorsWriter::finish() {
    if (written_ != expected_) {
        throw Error(path_.string() + ": " + std::to_string(written_) +
                    " bytes of tensor data were written, but the header describes " +
                    std::to_string(expected_));
    }
    const int fd = std::exchange(fd_, -1);
    if (close(fd) != 0) {
        throw Error(path_.string() + ": writing it failed: " + errno_text(errno));
    }
    staged_->publish();
    finished_ = true;
}

void write_safetensors(const std::filesystem::path& path, Leftovers* leftovers,
                       std::span<const TensorData> tensors,
                       const std::map<std::string, std::string, std::less<>>& metadata) {
    std::vector<SafetensorsWriter::Entry> entries;
    std::map<std::string_view, const TensorData*> by_name;
    for (const TensorData& tensor : tensors) {
        const TensorView shape = TensorView::dense(tensor.dtype, tensor.shape, 0, nullptr);
        if (shape.nbytes() != tensor.bytes.size()) {
            throw Error(path.string() + ": tensor " + tensor.name + " has " +
                        std::to_string(tensor.bytes.size()) + " bytes, but " + shape.describe() +
                        " needs " + std::to_string(shape.nbytes()));
        }
        entries.push_back({tensor.name, tensor.dtype, tensor.shape});
        by_name.emplace(tensor.name, &tensor);
    }
    SafetensorsWriter writer(path, leftovers, entries, metadata);
    for (const SafetensorsWriter::Entry& entry : writer.order()) {
        writer.write(by_name.at(entry.name)->bytes);
    }
    writer.finish();
}

}  // namespace kinomtl::runtime
