// Content and source identities, as a run log records them (fingerprints.hpp): a file's SHA-256;
// payload_digest of three payloads; and artifact_fingerprint of a Hugging Face blob link, a link to
// a blob whose name is not lowercase hex, a small file, a file of exactly the 16 MiB limit, a
// larger one, a directory through a link, and a path that is not there; and resolve_path, each
// link's target as the link spells it rather than in the case a volume finds it.
#include "config/fingerprints.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "config/user_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
namespace fs = std::filesystem;
using V = text::Value;

constexpr char kAbc[] = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

void write(const fs::path& path, const std::string& text) {
    std::ofstream(path, std::ios::binary) << text;
}

// A file of `bytes` zeros, sparse.
void zeros(const fs::path& path, off_t bytes) {
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0 || ::ftruncate(fd, bytes) != 0) {
        throw Error("cannot make " + path.string());
    }
    ::close(fd);
}

std::int64_t mtime_ns(const struct stat& info) {
    return static_cast<std::int64_t>(info.st_mtimespec.tv_sec) * 1000000000 +
           info.st_mtimespec.tv_nsec;
}

struct stat stat_of(const fs::path& path) {
    struct stat info{};
    if (::stat(path.c_str(), &info) != 0) {
        throw Error("cannot stat " + path.string());
    }
    return info;
}

void check_payload_digest() {
    // payload_digest of each payload, against its expected digest.
    V file;
    file.set("device", V::from_integer(16777234));
    file.set("inode", V::from_integer(1234567));
    file.set("size", V::from_integer(42));
    file.set("mtime_ns", V::from_integer(1761500000123456789));
    V first;
    first.set("file", file);
    KINOMTL_EXPECT(config::payload_digest(first) == "5b5a4520accf409df10c",
                   "payload_digest of a file reference");
    V source;
    source.set("path", V::from_string("/models/gemma/config.json"));
    source.set("size", V::from_integer(1234));
    source.set("mtime_ns", V::from_integer(1700000000000000000));
    V second;
    second.set("source", source);
    KINOMTL_EXPECT(config::payload_digest(second) == "9fc239feb42c11513cda",
                   "payload_digest of a source signature");
    V accented;
    accented.set("path", V::from_string("/models/caf\xc3\xa9/config.json"));
    accented.set("size", V::from_integer(7));
    accented.set("mtime_ns", V::from_integer(5));
    V third;
    third.set("source", accented);
    KINOMTL_EXPECT(config::payload_digest(third) == "b75e148e71cd602a2a97",
                   "payload_digest of a path outside ASCII");
}

void check_artifacts(const fs::path& root) {
    write(root / "abc.txt", "abc");
    KINOMTL_EXPECT(config::file_sha256(root / "abc.txt") == kAbc, "file_sha256 of abc");
    KINOMTL_EXPECT(config::artifact_fingerprint(root / "abc.txt") == kAbc,
                   "a small file is fingerprinted by its content");

    // A Hugging Face snapshot's link names its blob by the blob's SHA-256.
    const std::string name(64, 'e');
    fs::create_directories(root / "blobs");
    fs::create_directories(root / "snapshot");
    write(root / "blobs" / name, "x");
    fs::create_symlink(fs::path("..") / "blobs" / name, root / "snapshot" / "model.safetensors");
    KINOMTL_EXPECT(
        config::artifact_fingerprint(root / "snapshot" / "model.safetensors") == "sha256:" + name,
        "a link to a blob takes the blob's name");
    // The name as the link spells it, though this volume may find the blob by another case.
    const std::string upper(64, 'D');
    write(root / "blobs" / upper, "abc");
    fs::create_symlink(fs::path("..") / "blobs" / upper, root / "snapshot" / "upper.safetensors");
    KINOMTL_EXPECT(config::artifact_fingerprint(root / "snapshot" / "upper.safetensors") == kAbc,
                   "a blob name that is not lowercase hex is not trusted");

    zeros(root / "limit.bin", 16 * 1024 * 1024);
    KINOMTL_EXPECT(config::artifact_fingerprint(root / "limit.bin") ==
                       "sha256:080acf35a507ac9849cfcba47dc2ad83e01b75663a516279c8b9d243b719643e",
                   "a file of exactly 16 MiB is still hashed");
    zeros(root / "large.bin", 16 * 1024 * 1024 + 1);
    const struct stat large = stat_of(root / "large.bin");
    V reference;
    reference.set("device", V::from_integer(large.st_dev));
    reference.set("inode", V::from_integer(large.st_ino));
    reference.set("size", V::from_integer(large.st_size));
    reference.set("mtime_ns", V::from_integer(mtime_ns(large)));
    V payload;
    payload.set("file", reference);
    KINOMTL_EXPECT(config::artifact_fingerprint(root / "large.bin") ==
                       "local-file:" + config::payload_digest(payload),
                   "a larger file is identified by its device, inode, size and time");

    // A directory, through a link, by its config.json with every link resolved.
    fs::create_directories(root / "gemma");
    write(root / "gemma" / "config.json", "{}");
    fs::create_directory_symlink("gemma", root / "linked");
    const fs::path config = fs::canonical(root / "gemma" / "config.json");
    const struct stat info = stat_of(config);
    V signature;
    signature.set("path", V::from_string(config.string()));
    signature.set("size", V::from_integer(info.st_size));
    signature.set("mtime_ns", V::from_integer(mtime_ns(info)));
    V source;
    source.set("source", signature);
    KINOMTL_EXPECT(config::source_fingerprint(root / "linked") == config::payload_digest(source),
                   "a directory's source is its config.json, links resolved");
    KINOMTL_EXPECT(
        config::artifact_fingerprint(root / "linked") == "source:" + config::payload_digest(source),
        "a directory is fingerprinted by its source");

    std::string refusal;
    try {
        config::artifact_fingerprint(root / "missing.safetensors");
    } catch (const Error& error) {
        refusal = error.what();
    }
    KINOMTL_EXPECT(refusal == "artifact does not exist: " + (root / "missing.safetensors").string(),
                   "a missing artifact is refused: " + refusal);
}

// resolve_path on one tree: a link's target as the link spells it, a loop left at the link, a
// missing part kept, "." and ".." in order, a chain of links, and a relative path made absolute.
void check_resolve(const fs::path& base) {
    const fs::path root = fs::canonical(base) / "tree";
    fs::create_directories(root / "dir");
    write(root / "dir" / "Blob", "");
    fs::create_symlink("dir/blob", root / "lower");
    fs::create_symlink("loop2", root / "loop1");
    fs::create_symlink("loop1", root / "loop2");
    fs::create_directory_symlink(root / "dir", root / "absolute");
    fs::create_directory_symlink("absolute", root / "chain");
    const std::pair<std::string, std::string> cases[] = {{"lower", "dir/blob"},
                                                         {"loop1", "loop1"},
                                                         {"chain/Blob", "dir/Blob"},
                                                         {"missing/x", "missing/x"},
                                                         {"dir/../dir/./Blob", "dir/Blob"},
                                                         {"chain/../lower", "dir/blob"},
                                                         {"dir/", "dir"}};
    for (const auto& [given, expected] : cases) {
        const fs::path got = config::resolve_path((root / given).string());
        KINOMTL_EXPECT(got == root / expected, given + " resolves to " + got.string());
    }
    KINOMTL_EXPECT(config::resolve_path("relative/x") == fs::current_path() / "relative" / "x",
                   "a relative path is made absolute");
    KINOMTL_EXPECT(config::resolve_path("/") == "/", "the root is itself");
}

}  // namespace

int main() {
    return test::run("fingerprints", [] {
        test::TemporaryDirectory dir;
        check_payload_digest();
        check_artifacts(dir.path);
        check_resolve(dir.path);
    });
}
