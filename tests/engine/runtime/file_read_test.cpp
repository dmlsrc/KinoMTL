// Packed asynchronous reads preserve exact file bytes at arbitrary offsets, including across
// files and chunk boundaries. Completed storage is reusable and visible to Metal 4 kernels;
// invalid ranges, truncated files, and canceled reads never expose a successful buffer; a source
// replaced or removed at its path still reads the file its mapping reads.
#include "engine/runtime/file_read.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "engine/kernels/rms_norm.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::FileReadRange;
namespace fs = std::filesystem;

using test::thrown;

runtime::SafetensorsFile write_bytes(const fs::path& path, const std::vector<std::uint8_t>& data) {
    const runtime::TensorData tensor{
        "data", runtime::DType::u8, {static_cast<std::int64_t>(data.size())}, test::as_bytes(data)};
    runtime::write_safetensors(path, nullptr, std::span(&tensor, 1));
    return runtime::SafetensorsFile(path);
}

void check_packing_and_reuse(runtime::Gpu& gpu, const fs::path& directory) {
    std::vector<std::uint8_t> a(257), b(4097);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<std::uint8_t>(3 * i + 7);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<std::uint8_t>(5 * i + 29);
    const auto first = write_bytes(directory / "first.safetensors", a);
    // UTF-8 for "e with acute" exercises a representable non-ASCII filesystem path.
    const auto second = write_bytes(directory / "second_\xc3\xa9.safetensors", b);
    const auto a_start = first.tensor("data").offset;
    const auto b_start = second.tensor("data").offset;
    runtime::FileRead read(gpu, runtime::Residency::activations);
    KINOMTL_EXPECT(thrown([&] { read.buffer(); }).contains("not completed"),
                   "unstarted storage is not exposed");
    const std::array ranges{FileReadRange{&second, b_start + 19, 65, 48},
                            FileReadRange{&first, a_start + 28, 19, 17},
                            FileReadRange{&first, a_start + 11, 17, 0}};
    read.start(ranges, 113);
    KINOMTL_EXPECT(thrown([&] { read.buffer(); }).contains("not completed"),
                   "a read needs successful finish before storage is exposed");
    read.finish();
    const auto bytes = read.buffer().bytes();
    KINOMTL_EXPECT(
        std::ranges::equal(bytes.subspan(0, 36).read(), test::as_bytes(a).subspan(11, 36)),
        "adjacent unsorted ranges from the first file arrive unchanged");
    KINOMTL_EXPECT(
        std::ranges::equal(bytes.subspan(48, 65).read(), test::as_bytes(b).subspan(19, 65)),
        "a second file with a UTF-8 path reaches its independent destination");
    const auto address = read.buffer().gpu_address();
    const std::array smaller{FileReadRange{&second, b_start + 3, 9, 0}};
    read.start(smaller, 9);
    read.finish();
    KINOMTL_EXPECT(read.buffer().gpu_address() == address,
                   "a smaller later read reuses its completed storage");
    KINOMTL_EXPECT(std::ranges::equal(read.buffer().bytes().subspan(0, 9).read(),
                                      test::as_bytes(b).subspan(3, 9)),
                   "reuse replaces the prior bytes with the new range");
    read.start({}, 0);
    read.finish();
    KINOMTL_EXPECT(read.buffer().gpu_address() == address, "an empty read keeps reusable storage");

    // A range larger than one I/O chunk, after a smaller allocation, protects growth and tails.
    std::vector<std::uint8_t> large(32 * 1024 * 1024 + 67);
    for (std::size_t i = 0; i < large.size(); ++i)
        large[i] = static_cast<std::uint8_t>((i * 13 + i / 4096) & 255);
    const auto big = write_bytes(directory / "large.safetensors", large);
    const auto count = large.size() - 1;
    const std::array grown{FileReadRange{&big, big.tensor("data").offset + 1, count, 0}};
    read.start(grown, count);
    read.finish();
    KINOMTL_EXPECT(std::ranges::equal(read.buffer().bytes().subspan(0, count).read(),
                                      test::as_bytes(large).subspan(1)),
                   "a grown read preserves every byte across a 32 MiB chunk boundary");
}

void check_gpu_consumer(runtime::Gpu& gpu, const fs::path& directory) {
    constexpr std::int64_t width = 32;
    const std::vector<_Float16> x(width, static_cast<_Float16>(0.5f));
    std::vector<_Float16> w(width);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<_Float16>(i + 1);
    const std::array tensors{
        runtime::TensorData{"x", runtime::DType::f16, {1, width}, test::as_bytes(x)},
        runtime::TensorData{"w", runtime::DType::f16, {width}, test::as_bytes(w)}};
    const fs::path path = directory / "norm.safetensors";
    runtime::write_safetensors(path, nullptr, tensors);
    const runtime::SafetensorsFile file(path);
    runtime::FileRead read(gpu, runtime::Residency::activations);
    const std::array ranges{FileReadRange{&file, file.tensor("x").offset, x.size() * 2, 0},
                            FileReadRange{&file, file.tensor("w").offset, w.size() * 2, 64}};
    read.start(ranges, 128);
    read.finish();
    const kernels::RmsNormWeighted norm(gpu, width);
    auto output = runtime::shared_buffer(gpu, x.size() * 2, runtime::Residency::activations,
                                         "file read consumer");
    auto commands = gpu.begin("packed file read consumer");
    norm.encode(commands, runtime::view(read.buffer(), runtime::DType::f16, {1, width}),
                runtime::view(read.buffer(), runtime::DType::f16, {width}, 64),
                runtime::view(output, runtime::DType::f16, {1, width}), 0.0f, 0.0f);
    gpu.wait(gpu.commit(commands));
    KINOMTL_EXPECT(std::ranges::equal(output.bytes().read(), test::as_bytes(w)),
                   "Metal 4 consumes the completed bytes: norm of constant 0.5 equals the weights");
}

void check_failures(runtime::Gpu& gpu, const fs::path& directory) {
    const std::vector<std::uint8_t> bytes(128, 19);
    const auto file = write_bytes(directory / "bounds.safetensors", bytes);
    runtime::FileRead read(gpu, runtime::Residency::activations);
    std::stop_source early_stop;
    early_stop.request_stop();
    read.finish(early_stop.get_token());
    KINOMTL_EXPECT(thrown([&] { read.buffer(); }).contains("not completed"),
                   "finishing an unstarted reader is benign and exposes no storage");
    read.start({}, 0);
    KINOMTL_EXPECT(!read.buffer().valid(), "an empty read allocates no storage");
    const auto offset = file.tensor("data").offset;
    const auto rejected = [&](FileReadRange range, std::size_t total, const char* reason) {
        KINOMTL_EXPECT(thrown([&] { read.start(std::span(&range, 1), total); }).contains(reason),
                       std::string("refuses ") + reason);
        KINOMTL_EXPECT(thrown([&] { read.buffer(); }).contains("not completed"),
                       "a rejected range exposes no successful buffer");
    };
    rejected({nullptr, 0, 1, 0}, 1, "source file");
    rejected({&file, file.file_size(), 1, 0}, 1, "source range");
    rejected({&file, std::numeric_limits<std::uint64_t>::max(), 1, 0}, 1, "source range");
    rejected({&file, offset, 2, 3}, 4, "destination range");
    const std::array overlaps{FileReadRange{&file, offset, 10, 0},
                              FileReadRange{&file, offset + 10, 10, 9}};
    KINOMTL_EXPECT(thrown([&] { read.start(overlaps, 20); }).contains("overlap"),
                   "overlapping destination writes are refused before I/O");
    const auto truncated = write_bytes(directory / "truncated.safetensors", bytes);
    fs::resize_file(truncated.path(), truncated.tensor("data").offset + 1);
    runtime::FileRead failed(gpu, runtime::Residency::activations);
    const std::array truncated_range{
        FileReadRange{&truncated, truncated.tensor("data").offset, bytes.size(), 0}};
    KINOMTL_EXPECT(
        thrown([&] { failed.start(truncated_range, bytes.size()); }).contains("size changed"),
        "a source truncated after metadata validation is refused before I/O submission");
    KINOMTL_EXPECT(thrown([&] { failed.buffer(); }).contains("not completed"),
                   "a short source exposes no successful buffer");

    runtime::FileRead canceled(gpu, runtime::Residency::activations);
    const std::array valid{FileReadRange{&file, offset, bytes.size(), 0}};
    canceled.start(valid, bytes.size());
    std::stop_source stop;
    stop.request_stop();
    bool was_canceled = false;
    try {
        canceled.finish(stop.get_token());
    } catch (const Canceled&) {
        was_canceled = true;
    }
    KINOMTL_EXPECT(was_canceled, "a requested stop cancels and drains before returning Canceled");
    KINOMTL_EXPECT(thrown([&] { canceled.buffer(); }).contains("canceled"),
                   "canceled data is never exposed as a successful read");
    {
        runtime::FileRead abandoned(gpu, runtime::Residency::activations);
        abandoned.start(valid, bytes.size());
        // Destruction must cancel and drain a read that the caller never finishes.
    }
}

// A source replaced or removed at its path after it was opened: the reader reads the file its
// mapping reads, never another file's bytes under the header checked against the first.
void check_replaced_sources(runtime::Gpu& gpu, const fs::path& directory) {
    std::vector<std::uint8_t> original(128), other(128);
    for (std::size_t i = 0; i < original.size(); ++i) {
        original[i] = static_cast<std::uint8_t>(3 * i + 1);
        other[i] = static_cast<std::uint8_t>(~original[i]);
    }
    const auto replaced = write_bytes(directory / "replaced.safetensors", original);
    write_bytes(directory / "replacement.safetensors", other);
    fs::rename(directory / "replacement.safetensors", replaced.path());
    const auto removed = write_bytes(directory / "removed.safetensors", original);
    fs::remove(removed.path());
    for (const auto& [source, what] :
         {std::pair{&replaced, "replaced"}, std::pair{&removed, "removed"}}) {
        runtime::FileRead read(gpu, runtime::Residency::activations);
        const std::array range{
            FileReadRange{source, source->tensor("data").offset, original.size(), 0}};
        read.start(range, original.size());
        read.finish();
        KINOMTL_EXPECT(
            std::ranges::equal(read.buffer().bytes().read().first(original.size()),
                               test::as_bytes(original)),
            std::string("a source ") + what + " at its path reads the bytes its mapping reads");
    }
}

void check_reader_lifetimes(const fs::path& directory) {
    std::vector<std::uint8_t> bytes(257);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>(7 * i + 13);
    const auto file = write_bytes(directory / "reader_lifetimes.safetensors", bytes);
    const auto offset = file.tensor("data").offset;
    const std::array ranges{FileReadRange{&file, offset + 1, 65, 0}};
    // Readers across successive device owners must remain usable without accumulating workers.
    for (int context = 0; context < 2; ++context) {
        runtime::Gpu gpu;
        for (int iteration = 0; iteration < 8; ++iteration) {
            runtime::FileRead read(gpu, runtime::Residency::activations);
            read.start(ranges, 65);
            read.finish();
            KINOMTL_EXPECT(std::ranges::equal(read.buffer().bytes().read(),
                                              test::as_bytes(bytes).subspan(1, 65)),
                           "successive readers and device owners preserve their source bytes");
        }
    }
    runtime::Gpu first_gpu;
    runtime::Gpu second_gpu;
    runtime::FileRead first(first_gpu, runtime::Residency::activations);
    runtime::FileRead second(second_gpu, runtime::Residency::activations);
    const std::array other{FileReadRange{&file, offset + 101, 93, 0}};
    first.start(ranges, 65);
    second.start(other, 93);
    second.finish();
    KINOMTL_EXPECT(thrown([&] { first.buffer(); }).contains("not completed"),
                   "finishing one reader does not publish a different reader's storage");
    first.finish();
    KINOMTL_EXPECT(
        std::ranges::equal(first.buffer().bytes().read(), test::as_bytes(bytes).subspan(1, 65)) &&
            std::ranges::equal(second.buffer().bytes().read(),
                               test::as_bytes(bytes).subspan(101, 93)),
        "two outstanding read contexts complete independently in reverse wait order");
}

}  // namespace

int main() {
    return test::run("file_read", [] {
        const test::TemporaryDirectory directory;
        runtime::Gpu gpu;
        check_packing_and_reuse(gpu, directory.path);
        check_gpu_consumer(gpu, directory.path);
        check_failures(gpu, directory.path);
        check_replaced_sources(gpu, directory.path);
        check_reader_lifetimes(directory.path);
    });
}
