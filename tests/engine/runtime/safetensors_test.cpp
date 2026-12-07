// Safetensors files: what write_safetensors writes reads back unchanged and never replaces an
// existing file; with windows shorter than the file, every tensor lies inside one window, and a
// tensor bound by address inside a later window, at an offset that is not page aligned, is what
// the GPU reads; windows over a component's tensors leave the rest of the file unmapped; a file
// written in pieces appears only when every byte has arrived; malformed files, a header that names
// anything twice among them, are refused with the problem named, and a name keeps a leading
// U+FEFF; a single write of more than 2 GiB lands whole; the pages the GPU reads through
// windows are never copied into the process's own memory; and a stage reads the tensors it is
// given, run by run and in pieces, into a buffer the GPU reads them from.
#include "engine/runtime/safetensors.hpp"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <print>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine/kernels/rms_norm.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "kinomtl/error.hpp"
#include "tests/engine/kernels/rms_norm_reference.hpp"
#include "tests/support/fp16_tolerance.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using test::as_bytes;
using test::TemporaryDirectory;

constexpr std::int64_t kWidth = 3840;
constexpr std::int64_t kRows = 3;

// filler (F32, the largest tensor) comes first, then w and x: x starts 43,880 bytes in and ends
// past the first 64 KiB, so with 64 KiB windows only the second window holds it.
fs::path write_example(const fs::path& directory, const std::vector<_Float16>& x,
                       const std::vector<_Float16>& w) {
    const std::vector<float> filler(9000, 0.5f);
    const runtime::TensorData tensors[] = {
        {"x", runtime::DType::f16, {kRows, kWidth}, as_bytes(x)},
        {"w", runtime::DType::f16, {kWidth}, as_bytes(w)},
        {"filler", runtime::DType::f32, {9000}, as_bytes(filler)},
    };
    const fs::path path = directory / "example.safetensors";
    runtime::write_safetensors(path, nullptr, tensors, {{"purpose", "KinoMTL window test"}});
    return path;
}

void check_round_trip(const runtime::SafetensorsFile& file, const std::vector<_Float16>& x,
                      const std::vector<_Float16>& w) {
    KINOMTL_EXPECT(file.tensors().size() == 3, "the file holds 3 tensors");
    KINOMTL_EXPECT(file.metadata().count("purpose") == 1 &&
                       file.metadata().at("purpose") == "KinoMTL window test",
                   "the metadata reads back");
    const runtime::TensorInfo& x_info = file.tensor("x");
    KINOMTL_EXPECT((x_info.dtype == runtime::DType::f16 &&
                    x_info.shape == std::vector<std::int64_t>{kRows, kWidth}),
                   "x reads back as F16 [3, 3840]");
    const std::span<const std::byte> x_bytes = file.bytes(x_info);
    KINOMTL_EXPECT(
        x_bytes.size() == x.size() * sizeof(_Float16) && std::ranges::equal(x_bytes, as_bytes(x)),
        "x's bytes read back unchanged");
    const std::span<const std::byte> w_bytes = file.bytes(file.tensor("w"));
    KINOMTL_EXPECT(
        w_bytes.size() == w.size() * sizeof(_Float16) && std::ranges::equal(w_bytes, as_bytes(w)),
        "w's bytes read back unchanged");
    for (const runtime::TensorInfo& tensor : file.tensors()) {
        KINOMTL_EXPECT(tensor.offset % runtime::dtype_size(tensor.dtype) == 0,
                       tensor.name + " is aligned to its element size");
    }
}

// RMSNorm on the GPU of the x and w that `x_view` and `w_view` reach, against its exact value from
// `x` and `w`: the worst error in units of the FP16 tolerance.
test::Fp16Agreement rms_norm_through(runtime::Gpu& gpu, const runtime::TensorView& x_view,
                                     const runtime::TensorView& w_view,
                                     const std::vector<_Float16>& x, const std::vector<_Float16>& w,
                                     std::string_view label) {
    const kernels::RmsNormWeighted norm(gpu, kWidth);
    runtime::Buffer y_buffer = gpu.new_buffer(x.size() * sizeof(_Float16), runtime::Storage::shared,
                                              runtime::Residency::activations, label);
    runtime::CommandBuffer commands = gpu.begin(label);
    norm.encode(commands, x_view, w_view,
                runtime::view(y_buffer, runtime::DType::f16, {kRows, kWidth}), 1.0e-6f, 1.0f);
    gpu.wait(gpu.commit(commands));
    const std::vector<double> exact =
        test::rms_norm_exact(x, w, static_cast<std::size_t>(kWidth), 1.0e-6f, 1.0f);
    return test::compare_fp16(
        y_buffer.bytes().subspan(0, x.size() * sizeof(_Float16)).values<_Float16>(), exact);
}

void check_windows(runtime::Gpu& gpu, const runtime::SafetensorsFile& file,
                   const std::vector<_Float16>& x, const std::vector<_Float16>& w) {
    const std::uint64_t page = static_cast<std::uint64_t>(getpagesize());
    const runtime::FileWindows windows(gpu, file, runtime::Residency::activations, 4 * page);
    KINOMTL_EXPECT(windows.count() >= 2, "a file longer than the window limit needs " +
                                             std::to_string(windows.count()) + " windows");
    for (const runtime::TensorInfo& tensor : file.tensors()) {
        const std::size_t index = windows.window_of(tensor);
        KINOMTL_EXPECT(tensor.offset >= windows.window_start(index) &&
                           tensor.offset + tensor.size <=
                               windows.window_start(index) + windows.window_length(index),
                       tensor.name + " lies inside window " + std::to_string(index));
    }
    const runtime::TensorInfo& x_info = file.tensor("x");
    const std::size_t x_window = windows.window_of(x_info);
    const runtime::TensorView mapped = windows.view(x_info);
    KINOMTL_EXPECT(mapped.host.size() == x_info.size && !mapped.host.writable(),
                   "a mapped tensor exposes exactly its read-only bytes");
    try {
        mapped.host.store<_Float16>(0, static_cast<_Float16>(0));
        KINOMTL_EXPECT(false, "a mapped tensor allowed a host write");
    } catch (const Error&) {
    }
    const std::uint64_t in_window = x_info.offset - windows.window_start(x_window);
    KINOMTL_EXPECT(x_info.offset + x_info.size > windows.window_length(0),
                   "x extends past the first window, so only a later window holds it");
    KINOMTL_EXPECT(windows.window_start(x_window) > 0 && in_window % page != 0,
                   "x binds inside a later window at an offset that is not page aligned");

    const test::Fp16Agreement agreement = rms_norm_through(
        gpu, windows.view(x_info), windows.view("w"), x, w, "safetensors window test");
    std::print("rms_norm on tensors bound from {:d} windows: worst error {:.3f} of the tolerance\n",
               windows.count(), agreement.worst);
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   "the GPU read x and w from their windows");
}

// The pages of the mapping region holding `address` that the process holds privately copied,
// from the kernel's record of the region.
unsigned int copied_pages(const void* address) {
    auto start = reinterpret_cast<mach_vm_address_t>(address);
    mach_vm_size_t size = 0;
    vm_region_extended_info_data_t info{};
    mach_msg_type_number_t count = VM_REGION_EXTENDED_INFO_COUNT;
    mach_port_t object = MACH_PORT_NULL;
    if (mach_vm_region(mach_task_self(), &start, &size, VM_REGION_EXTENDED_INFO,
                       reinterpret_cast<vm_region_info_t>(&info), &count,
                       &object) != KERN_SUCCESS) {
        throw std::runtime_error("mach_vm_region failed");
    }
    return info.pages_shared_now_private;
}

// The GPU reads x and w through windows into weights residency, as a model's bind does, and once
// the windows are gone the mapping holds none of their pages as private copies. A private mapping
// would hold every page a window wired, a second copy of a checkpoint that only compression or
// swap can take back.
void check_no_page_copies(runtime::Gpu& gpu, const fs::path& path, const std::vector<_Float16>& x,
                          const std::vector<_Float16>& w) {
    const runtime::SafetensorsFile file(path);
    {
        const runtime::FileWindows windows(gpu, file, runtime::Residency::weights);
        const test::Fp16Agreement agreement = rms_norm_through(
            gpu, windows.view("x"), windows.view("w"), x, w, "safetensors copy test");
        KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                       "the GPU read x and w through windows into weights residency");
    }
    // The driver lets go of a released window's pages a little later, 0.19 to 0.26 s on the M1
    // Max, and only then do a private mapping's copies show; watch for 0.75 s.
    const void* x_bytes = file.bytes(file.tensor("x")).data();
    unsigned int copied = copied_pages(x_bytes);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(750);
    while (copied == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        copied = copied_pages(x_bytes);
    }
    std::print("pages of the mapping copied within 0.75 s of the windows' release: {:d}\n", copied);
    KINOMTL_EXPECT(copied == 0, "the mapping holds " + std::to_string(copied) +
                                    " pages the GPU read as private copies");
}

// Writes a file with the given 8-byte header length, JSON header and data bytes.
fs::path write_raw(const fs::path& directory, const std::string& name, std::uint64_t length,
                   const std::string& header, std::size_t data_bytes) {
    const fs::path path = directory / name;
    std::ofstream out(path, std::ios::binary);
    for (int i = 0; i < 8; ++i) {
        out.put(static_cast<char>((length >> (8 * i)) & 0xff));
    }
    out << header << std::string(data_bytes, '\0');
    return path;
}

fs::path write_raw(const fs::path& directory, const std::string& name, const std::string& header,
                   std::size_t data_bytes) {
    return write_raw(directory, name, header.size(), header, data_bytes);
}

void expect_refused(const fs::path& path, const std::string& problem,
                    std::source_location where = std::source_location::current()) {
    test::expect_refused([&] { const runtime::SafetensorsFile file(path); },
                         path.filename().string(), problem, where);
}

void check_malformed(const fs::path& directory, const fs::path& valid) {
    const fs::path truncated = directory / "truncated.safetensors";
    fs::copy_file(valid, truncated);
    fs::resize_file(truncated, fs::file_size(valid) - 100);
    expect_refused(truncated, "its data ends at byte");

    expect_refused(write_raw(directory, "long_header.safetensors", 1000, "{}", 0),
                   "does not fit in the file");
    expect_refused(write_raw(directory, "not_json.safetensors", "{not json", 0), "not valid JSON");
    expect_refused(write_raw(directory, "size.safetensors",
                             R"({"t":{"dtype":"F16","shape":[4],"data_offsets":[0,6]}})", 6),
                   "need 8");
    expect_refused(write_raw(directory, "gap.safetensors",
                             R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                             R"("b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}})",
                             12),
                   "do not tile");
    expect_refused(write_raw(directory, "float.safetensors",
                             R"({"t":{"dtype":"F32","shape":[1],"data_offsets":[0.0,4]}})", 4),
                   "not two non-negative integers");
    expect_refused(write_raw(directory, "dtype.safetensors",
                             R"({"t":{"dtype":"F12","shape":[1],"data_offsets":[0,2]}})", 2),
                   "is not supported");
    // Names that differ only after a NUL would read as one name through a C string.
    expect_refused(write_raw(directory, "nul.safetensors",
                             R"({"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},)"
                             R"("w\u0000x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
                             2),
                   "NUL");
    // A name given twice, where either copy alone would be read: readers differ on which counts.
    expect_refused(write_raw(directory, "repeated.safetensors",
                             R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                             R"("w":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}})",
                             8),
                   "names w twice");
    expect_refused(write_raw(directory, "repeated_field.safetensors",
                             R"({"w":{"dtype":"F32","dtype":"I32",)"
                             R"("shape":[1],"data_offsets":[0,4]}})",
                             4),
                   "names dtype twice");
    expect_refused(write_raw(directory, "repeated_metadata.safetensors",
                             R"({"__metadata__":{"a":"1","a":"2"},)"
                             R"("w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
                             1),
                   "names a twice");
    // Extents and offsets are integers within 64 bits, not booleans.
    expect_refused(write_raw(directory, "boolean.safetensors",
                             R"({"t":{"dtype":"U8","shape":[true],"data_offsets":[0,1]}})", 1),
                   "something other than a non-negative integer");
    expect_refused(write_raw(directory, "wide.safetensors",
                             R"({"t":{"dtype":"U8","shape":[1],)"
                             R"("data_offsets":[0,18446744073709551616]}})",
                             1),
                   "not two non-negative integers");
}

// A name that starts with U+FEFF keeps it, so it is never found under the name without it.
void check_leading_feff(const fs::path& directory) {
    const runtime::SafetensorsFile file(
        write_raw(directory, "feff.safetensors",
                  R"({"\ufeffw":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", 1));
    KINOMTL_EXPECT(file.find("w") == nullptr && file.find("\xEF\xBB\xBF"
                                                          "w") != nullptr,
                   "a name keeps its leading U+FEFF");
}

// A file built so that a window plan stepping by the window length less the largest tensor would
// need a window per page: its largest tensor is one page short of a window, and many small tensors
// follow. It still needs only about one window per window length less a page.
void check_window_count(runtime::Gpu& gpu, const fs::path& directory) {
    const std::uint64_t page = static_cast<std::uint64_t>(getpagesize());
    const std::vector<float> big(3 * page / sizeof(float), 1.0f);
    const std::vector<std::uint8_t> small(512, 7);
    std::vector<std::string> names;
    for (int i = 0; i < 200; ++i) {
        names.push_back("small" + std::to_string(1000 + i));
    }
    std::vector<runtime::TensorData> tensors = {
        {"big", runtime::DType::f32, {static_cast<std::int64_t>(big.size())}, as_bytes(big)}};
    for (const std::string& name : names) {
        tensors.push_back({name, runtime::DType::u8, {512}, as_bytes(small)});
    }
    const fs::path path = directory / "crafted.safetensors";
    runtime::write_safetensors(path, nullptr, tensors);
    const runtime::SafetensorsFile file(path);
    const runtime::FileWindows windows(gpu, file, runtime::Residency::activations, 4 * page);
    const std::uint64_t pages = (file.file_size() + page - 1) / page;
    const std::uint64_t bound = (pages + 2) / 3 + 1;  // one window per three pages, plus one
    std::print("crafted file of {:d} pages: {:d} windows, at most {:d} allowed\n",
               static_cast<unsigned long long>(pages), windows.count(),
               static_cast<unsigned long long>(bound));
    KINOMTL_EXPECT(windows.count() <= bound,
                   "a large tensor near the window limit does not multiply the windows");
    for (const runtime::TensorInfo& tensor : file.tensors()) {
        windows.window_of(tensor);  // throws if no window holds it
    }
}

void check_no_replacement(const fs::path& valid) {
    const std::uintmax_t size = fs::file_size(valid);
    const std::vector<float> one(1, 1.0f);
    const runtime::TensorData tensors[] = {{"t", runtime::DType::f32, {1}, as_bytes(one)}};
    try {
        runtime::write_safetensors(valid, nullptr, tensors);
        KINOMTL_EXPECT(false, "write_safetensors replaced an existing file");
    } catch (const Error& error) {
        KINOMTL_EXPECT(std::string(error.what()).find("already exists") != std::string::npos,
                       std::string("refusal names the existing file: ") + error.what());
    }
    KINOMTL_EXPECT(
        fs::file_size(valid) == size && runtime::SafetensorsFile(valid).tensors().size() == 3,
        "the existing file is unchanged");
}

// Windows over a component's tensors only: an unselected tensor of five pages between two
// selected ones splits them into two windows, lies in neither, and is not mapped; the GPU reads
// the selected tensors through their windows.
void check_component_windows(runtime::Gpu& gpu, const fs::path& directory,
                             const std::vector<_Float16>& x, const std::vector<_Float16>& w) {
    const std::uint64_t page = static_cast<std::uint64_t>(getpagesize());
    const std::vector<_Float16> gap(5 * page / sizeof(_Float16), static_cast<_Float16>(1.0f));
    // All F16, so the writer keeps name order: a_x, b_gap, c_w.
    const runtime::TensorData tensors[] = {
        {"a_x", runtime::DType::f16, {kRows, kWidth}, as_bytes(x)},
        {"b_gap", runtime::DType::f16, {static_cast<std::int64_t>(gap.size())}, as_bytes(gap)},
        {"c_w", runtime::DType::f16, {kWidth}, as_bytes(w)},
    };
    const fs::path path = directory / "component.safetensors";
    runtime::write_safetensors(path, nullptr, tensors);
    const runtime::SafetensorsFile file(path);
    const runtime::FileWindows windows(
        gpu, file, runtime::Residency::activations,
        [](const runtime::TensorInfo& tensor) { return tensor.name != "b_gap"; });
    const std::uint64_t mapped = windows.mapped_bytes();
    std::print("component windows: {:d} windows, {:d} of {:d} bytes mapped\n", windows.count(),
               static_cast<unsigned long long>(mapped),
               static_cast<unsigned long long>(file.file_size()));
    KINOMTL_EXPECT(windows.count() == 2, "two runs of selected tensors take two windows");
    // The gap's five pages share at most a partial page with each neighbor.
    const std::uint64_t file_pages = (file.file_size() + page - 1) / page * page;
    KINOMTL_EXPECT(mapped + 4 * page <= file_pages, "the unselected tensor's pages are not mapped");
    try {
        windows.view("b_gap");
        KINOMTL_EXPECT(false, "an unselected tensor was bound");
    } catch (const Error&) {
    }

    const test::Fp16Agreement agreement = rms_norm_through(
        gpu, windows.view("a_x"), windows.view("c_w"), x, w, "component window test");
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   "the GPU read the selected tensors through their windows");
}

// A stage of two runs, the unselected tensor between them left out: the staged tensors hold the
// file's bytes at their own alignment, the unselected one is refused, and the GPU reads the staged
// ones from the stage.
void check_stage(runtime::Gpu& gpu, const fs::path& directory, const std::vector<_Float16>& x,
                 const std::vector<_Float16>& w) {
    const std::uint64_t page = static_cast<std::uint64_t>(getpagesize());
    const std::vector<_Float16> gap(5 * page / sizeof(_Float16), static_cast<_Float16>(1.0f));
    // All F16, so the writer keeps name order: a_x, b_gap, c_w.
    const runtime::TensorData tensors[] = {
        {"a_x", runtime::DType::f16, {kRows, kWidth}, as_bytes(x)},
        {"b_gap", runtime::DType::f16, {static_cast<std::int64_t>(gap.size())}, as_bytes(gap)},
        {"c_w", runtime::DType::f16, {kWidth}, as_bytes(w)},
    };
    const fs::path path = directory / "stage.safetensors";
    runtime::write_safetensors(path, nullptr, tensors);
    const runtime::SafetensorsFile file(path);
    runtime::FileStage stage(gpu, file, runtime::Residency::activations);
    stage.read([](const runtime::TensorInfo& tensor) { return tensor.name != "b_gap"; });
    std::print("stage of two runs: {:d} of {:d} bytes staged\n", stage.staged_bytes(),
               static_cast<unsigned long long>(file.file_size()));
    const std::uint64_t file_pages = (file.file_size() + page - 1) / page * page;
    KINOMTL_EXPECT(stage.staged_bytes() + 4 * page <= file_pages,
                   "the unselected tensor's pages were staged");
    for (const char* name : {"a_x", "c_w"}) {
        const runtime::TensorInfo& info = file.tensor(name);
        const runtime::TensorView staged = stage.view(info);
        const std::span<const std::byte> bytes = file.bytes(info);
        KINOMTL_EXPECT(std::ranges::equal(staged.host.read(), bytes),
                       std::string(name) + " holds the file's bytes in the stage");
        KINOMTL_EXPECT(reinterpret_cast<std::uintptr_t>(staged.host.read().data()) % page ==
                           info.offset % page,
                       std::string(name) + " keeps its place within a page");
    }
    try {
        stage.view("b_gap");
        KINOMTL_EXPECT(false, "an unselected tensor was staged");
    } catch (const Error&) {
    }

    // A caller cannot reuse a staged name with different metadata to claim another byte range.
    const auto reject_forged = [&](const runtime::TensorInfo& info) {
        try {
            stage.view(info);
            KINOMTL_EXPECT(false, "a forged tensor description escaped the stage's bounds");
        } catch (const Error&) {
        }
    };
    runtime::TensorInfo forged = file.tensor("a_x");
    ++forged.offset;
    reject_forged(forged);
    forged = file.tensor("a_x");
    ++forged.size;
    reject_forged(forged);
    forged = file.tensor("a_x");
    ++forged.shape[0];
    reject_forged(forged);
    forged = file.tensor("a_x");
    forged.dtype = runtime::DType::bf16;
    reject_forged(forged);

    const test::Fp16Agreement agreement =
        rms_norm_through(gpu, stage.view("a_x"), stage.view("c_w"), x, w, "stage test");
    KINOMTL_EXPECT(agreement.all_finite && agreement.worst <= 1.0,
                   "the GPU read the staged tensors from the stage");

    const auto source_address = stage.view("a_x").address;
    const auto expect_unstaged = [&](std::string_view name) {
        try {
            stage.view(name);
            KINOMTL_EXPECT(false, "a cleared stage still exposes a tensor");
        } catch (const Error&) {
        }
    };
    stage.read([](const runtime::TensorInfo&) { return false; });
    KINOMTL_EXPECT(stage.staged_bytes() == 0, "an empty selection stages no bytes");
    expect_unstaged("a_x");
    expect_unstaged("c_w");
    stage.read([](const runtime::TensorInfo& tensor) { return tensor.name == "a_x"; });
    KINOMTL_EXPECT(stage.view("a_x").address == source_address &&
                       std::ranges::equal(stage.view("a_x").host.read(), as_bytes(x)),
                   "a smaller selection after an empty read reuses the completed storage");
    expect_unstaged("c_w");

    // A later read failure cannot expose bytes retained from a preceding successful selection.
    fs::resize_file(path, file.file_size() - sizeof(_Float16));
    try {
        stage.read([](const runtime::TensorInfo&) { return true; });
        KINOMTL_EXPECT(false, "a truncated source was accepted by the stage");
    } catch (const Error&) {
    }
    KINOMTL_EXPECT(stage.staged_bytes() == 0, "a failed read leaves no staged bytes");
    expect_unstaged("a_x");
    expect_unstaged("c_w");
}

// Reads longer than one 32 MiB piece, after a small one they must grow the stage past: two runs
// of three pieces, then one run of two, each read replacing the last, hold every byte of their
// tensors, and a later read of one tensor leaves the others unstaged.
void check_stage_pieces(runtime::Gpu& gpu, const fs::path& directory) {
    const auto pattern = [](std::size_t count, std::uint32_t seed) {
        std::vector<std::uint16_t> values(count);
        std::uint32_t state = seed;
        for (std::uint16_t& value : values) {
            state = state * 1664525u + 1013904223u;
            value = static_cast<std::uint16_t>(state >> 16);
        }
        return values;
    };
    // About 38 MiB, 2 KiB and 25 MiB, with odd element counts so no tensor ends on a page.
    const std::vector<std::uint16_t> a = pattern(20'000'001, 1), b = pattern(1'001, 2),
                                     c = pattern(13'000'003, 3);
    const runtime::TensorData tensors[] = {
        {"a", runtime::DType::f16, {static_cast<std::int64_t>(a.size())}, as_bytes(a)},
        {"b", runtime::DType::f16, {static_cast<std::int64_t>(b.size())}, as_bytes(b)},
        {"c", runtime::DType::f16, {static_cast<std::int64_t>(c.size())}, as_bytes(c)},
    };
    const fs::path path = directory / "stage_pieces.safetensors";
    runtime::write_safetensors(path, nullptr, tensors);
    const runtime::SafetensorsFile file(path);
    runtime::FileStage stage(gpu, file, runtime::Residency::activations);
    const auto check = [&](const std::vector<std::string>& names, const std::string& what) {
        stage.read([&](const runtime::TensorInfo& tensor) {
            return std::find(names.begin(), names.end(), tensor.name) != names.end();
        });
        for (const std::string& name : names) {
            const std::span<const std::byte> bytes = file.bytes(file.tensor(name));
            KINOMTL_EXPECT(std::ranges::equal(stage.view(name).host.read(), bytes),
                           what + ": " + name + " holds the file's bytes in the stage");
        }
    };
    // A first read of one small tensor, so the next one must grow the stage.
    check({"b"}, "one small tensor");
    check({"a", "c"}, "two runs");
    check({"a", "b", "c"}, "one run");
    // A read replaces the last: what it left out is no longer staged.
    check({"c"}, "a later read of one tensor");
    try {
        stage.view("a");
        KINOMTL_EXPECT(false, "a tensor of an earlier read is still staged");
    } catch (const Error&) {
    }
    fs::remove(path);
}

// A file written in pieces reads back whole, and appears only once finish() has every byte; a
// short or overlong write leaves nothing at the path.
void check_streaming_writer(const fs::path& directory) {
    std::vector<float> values(3000);
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = static_cast<float>(index) * 0.25f;
    }
    const std::span<const std::byte> bytes = as_bytes(values);
    const runtime::SafetensorsWriter::Entry entries[] = {
        {"v", runtime::DType::f32, {static_cast<std::int64_t>(values.size())}}};
    const fs::path path = directory / "streamed.safetensors";
    {
        runtime::SafetensorsWriter writer(path, nullptr, entries, {{"written", "in pieces"}});
        writer.write(bytes.subspan(0, 1000));
        writer.write(bytes.subspan(1000, 7001));
        writer.write(bytes.subspan(8001));
        KINOMTL_EXPECT(!fs::exists(path), "a file in progress is not at its path");
        writer.finish();
    }
    const runtime::SafetensorsFile file(path);
    const std::span<const std::byte> read = file.bytes(file.tensor("v"));
    KINOMTL_EXPECT(read.size() == bytes.size() && std::ranges::equal(read, bytes) &&
                       file.metadata().at("written") == "in pieces",
                   "a file written in pieces reads back whole");

    const fs::path short_path = directory / "short.safetensors";
    {
        runtime::SafetensorsWriter writer(short_path, nullptr, entries);
        writer.write(bytes.subspan(0, 100));
        try {
            writer.finish();
            KINOMTL_EXPECT(false, "a file missing bytes was finished");
        } catch (const Error&) {
        }
    }
    KINOMTL_EXPECT(!fs::exists(short_path), "a short file left something at its path");
    const fs::path long_path = directory / "long.safetensors";
    {
        runtime::SafetensorsWriter writer(long_path, nullptr, entries);
        writer.write(bytes);
        try {
            writer.write(bytes.subspan(0, 4));
            KINOMTL_EXPECT(false, "bytes past the header's tensors were written");
        } catch (const Error&) {
        }
    }
    KINOMTL_EXPECT(!fs::exists(long_path), "an overlong file left something at its path");
}

// One write of more than 2 GiB, as a one-tile decode of 721 frames at 1024x576 hands the writer
// 2.55 GB at once: write(2) takes at most INT_MAX bytes per call, so the writer splits it. The
// bytes come from anonymous pages, zero but for a marker at each end, unmapped before the read.
void check_large_write(const fs::path& directory) {
    constexpr std::size_t kBytes = (std::size_t{1} << 31) + 4096;
    const std::uint64_t first = 0x0123456789abcdefULL;
    const std::uint64_t last = 0xfedcba9876543210ULL;
    const runtime::SafetensorsWriter::Entry entries[] = {
        {"big", runtime::DType::f16, {static_cast<std::int64_t>(kBytes / 2)}}};
    const fs::path path = directory / "large.safetensors";
    {
        const runtime::Pages pages = runtime::allocate_pages(kBytes);
        const runtime::HostBytes bytes(pages.bytes().first(kBytes));
        bytes.store<std::uint64_t>(0, first);
        bytes.subspan(kBytes - sizeof(last)).store<std::uint64_t>(0, last);
        runtime::SafetensorsWriter writer(path, nullptr, entries);
        writer.write(bytes.read());
        writer.finish();
    }
    const runtime::SafetensorsFile file(path);
    const std::span<const std::byte> read = file.bytes(file.tensor("big"));
    KINOMTL_EXPECT(read.size() == kBytes &&
                       runtime::HostBytes(read).load<std::uint64_t>(0) == first &&
                       runtime::HostBytes(read.last(sizeof(last))).load<std::uint64_t>(0) == last,
                   "a write of more than 2 GiB reads back with both ends in place");
    fs::remove(path);
}

}  // namespace

int main() {
    return kinomtl::test::run("safetensors", [] {
        const TemporaryDirectory directory;
        const std::vector<_Float16> x =
            test::normal_f16(static_cast<std::size_t>(kRows * kWidth), 0.0f, 4.0f, 20261025);
        const std::vector<_Float16> w =
            test::normal_f16(static_cast<std::size_t>(kWidth), 0.0f, 0.02f, 20261026);
        const fs::path path = write_example(directory.path, x, w);
        const runtime::SafetensorsFile file(path);
        check_round_trip(file, x, w);
        runtime::Gpu gpu;
        check_windows(gpu, file, x, w);
        check_no_page_copies(gpu, path, x, w);
        check_window_count(gpu, directory.path);
        check_component_windows(gpu, directory.path, x, w);
        check_stage(gpu, directory.path, x, w);
        check_stage_pieces(gpu, directory.path);
        check_streaming_writer(directory.path);
        check_large_write(directory.path);
        check_malformed(directory.path, path);
        check_leading_feff(directory.path);
        check_no_replacement(path);
        // Writes go through a temporary name; none may be left behind.
        for (const fs::directory_entry& entry : fs::directory_iterator(directory.path)) {
            KINOMTL_EXPECT(entry.path().filename().string().find(".partial-") == std::string::npos,
                           "a temporary file was left behind: " + entry.path().string());
        }
    });
}
