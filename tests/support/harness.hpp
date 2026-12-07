// The tests' harness: checks that report and count failures, refusals captured and expected, a
// runner that turns failures and any exception into the exit status CTest reads, seeded FP16
// inputs, a fixed local time, and a temporary directory for files a test writes.
#pragma once

#include <sys/mount.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <limits>
#include <print>
#include <random>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "kinomtl/error.hpp"
#include "kinomtl/program.hpp"

namespace kinomtl::test {

// Clears the variables the configuration's environment layer reads, so a caller's shell does not
// reach a test of `generate`'s configuration that sets none.
inline void clear_configuration_environment() {
    // The names copied before unsetenv can change the environment's storage.
    std::vector<std::string> names;
    for (const std::string_view entry : environment_entries()) {
        const std::string_view name = entry.substr(0, entry.find('='));
        if (name.starts_with("KINOMTL_") || name == "HF_HOME") {
            names.emplace_back(name);
        }
    }
    for (const std::string& name : names) {
        unsetenv(name.c_str());
    }
}

// Where tests write their files: the RAM disk RAM_TEMP_DIR names, so a run writes nothing to the
// boot disk (one test writes 2 GiB), or the system's temporary directory where that variable is
// not set. A RAM_TEMP_DIR that is not a mounted file system of its own is an error, not a reason
// to fall back: as a plain directory on the boot disk it would take the same writes.
inline std::filesystem::path temporary_root() {
    const char* ram = std::getenv("RAM_TEMP_DIR");
    if (ram == nullptr || *ram == '\0') {
        return std::filesystem::temp_directory_path();
    }
    std::string root = ram;
    while (root.size() > 1 && root.back() == '/') {
        root.pop_back();
    }
    struct statfs info{};
    if (statfs(root.c_str(), &info) != 0 || root != info.f_mntonname) {
        throw std::runtime_error("RAM_TEMP_DIR is " + root +
                                 ", which is not a mounted file system of its own");
    }
    return root;
}

// A new directory under temporary_root(), removed with everything in it.
struct TemporaryDirectory {
    std::filesystem::path path;

    TemporaryDirectory() {
        std::string pattern = (temporary_root() / "kinomtl_test_XXXXXX").string();
        if (mkdtemp(pattern.data()) == nullptr) {
            throw std::runtime_error("cannot create a temporary directory");
        }
        path = pattern;
    }
    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

template <class T>
std::span<const std::byte> as_bytes(const std::vector<T>& values) {
    return std::as_bytes(std::span(values));
}

inline int& failures() {
    static int count = 0;
    return count;
}

// A fixed clock for tests of what local time a run prints or names: 2026-10-24 14:02:11 local time.
inline std::time_t fixed_local_time() {
    std::tm local{};
    local.tm_year = 2026 - 1900;
    local.tm_mon = 9;
    local.tm_mday = 24;
    local.tm_hour = 14;
    local.tm_min = 2;
    local.tm_sec = 11;
    local.tm_isdst = -1;
    return std::mktime(&local);
}

// Records a failure, with where and why, when `ok` is false.
inline bool expect(bool ok, const std::string& what, const char* file, int line) {
    if (!ok) {
        std::print(stderr, "{}:{:d}: FAILED: {}\n", file, line, what.c_str());
        ++failures();
    }
    return ok;
}

#define KINOMTL_EXPECT(condition, message) \
    ::kinomtl::test::expect((condition), (message), __FILE__, __LINE__)

// What `body` throws as an E: its message, or "none" when it throws nothing. Anything else it
// throws passes through, failing the test.
template <class E = Error, class Body>
std::string thrown(Body&& body) {
    try {
        body();
    } catch (const E& error) {
        return error.what();
    }
    return "none";
}

// Whether `body` throws an E.
template <class E = Error, class Body>
bool refused(Body&& body) {
    try {
        body();
    } catch (const E&) {
        return true;
    }
    return false;
}

// Expects `body` to throw an Error whose message holds `saying`. A failure reads "WHAT is
// refused", with what it was refused for and its message, at the line that called this.
template <class Body>
void expect_refused(Body&& body, std::string_view what, std::string_view saying = {},
                    std::source_location where = std::source_location::current()) {
    bool refused = false;
    std::string message;
    try {
        body();
    } catch (const Error& error) {
        refused = true;
        message = error.what();
    }
    expect(refused && message.find(saying) != std::string::npos,
           std::string(what) + " is refused" +
               (saying.empty() ? std::string() : ", saying " + std::string(saying)) +
               (refused ? ": " + message : std::string()),
           where.file_name(), static_cast<int>(where.line()));
}

// Runs `body` and returns the exit status: 0 when nothing failed and nothing was thrown.
template <class Body>
int run(const char* name, Body body) {
    try {
        body();
    } catch (const std::exception& error) {
        std::print(stderr, "{}: FAILED: {}\n", name, error.what());
        ++failures();
    }
    if (failures() == 0) {
        std::print("{}: passed\n", name);
    }
    return failures() == 0 ? 0 : 1;
}

// FP16's quiet NaN, for outputs a test expects a kernel to write. libc++ does not specialize
// std::numeric_limits for _Float16, whose quiet_NaN() is therefore 0.
inline _Float16 fp16_nan() {
    return static_cast<_Float16>(std::numeric_limits<float>::quiet_NaN());
}

// `count` values of mean + stddev * N(0, 1) from a generator seeded with `seed`, rounded to FP16.
inline std::vector<_Float16> normal_f16(std::size_t count, float mean, float stddev,
                                        std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<_Float16> values(count);
    for (_Float16& value : values) {
        value = static_cast<_Float16>(mean + stddev * normal(generator));
    }
    return values;
}

}  // namespace kinomtl::test
