#include "config/fingerprints.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

#include "config/serialization.hpp"
#include "config/user_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

namespace {

constexpr std::int64_t kContentHashLimit = 16 * 1024 * 1024;

std::string hex(std::span<const unsigned char> bytes) {
    static constexpr std::string_view digits = "0123456789abcdef";
    std::string out;
    for (const unsigned char byte : bytes) {
        out.push_back(digits[byte >> 4]);
        out.push_back(digits[byte & 0x0f]);
    }
    return out;
}

std::string sha256_hex(std::string_view bytes) {
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data());
    return hex(digest);
}

std::string file_digest(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw Error("cannot read " + path.string() + ": " + std::strerror(errno));
    }
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    std::vector<unsigned char> buffer(1 << 20);
    for (;;) {
        const ssize_t got = ::read(fd, buffer.data(), buffer.size());
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            const int error = errno;
            ::close(fd);
            throw Error("cannot read " + path.string() + ": " + std::strerror(error));
        }
        if (got == 0) {
            break;
        }
        CC_SHA256_Update(&context, buffer.data(), static_cast<CC_LONG>(got));
    }
    ::close(fd);
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    CC_SHA256_Final(digest.data(), &context);
    return hex(digest);
}

struct stat stat_of(const std::filesystem::path& path) {
    struct stat info{};
    if (::stat(path.c_str(), &info) != 0) {
        throw Error("cannot stat " + path.string() + ": " + std::strerror(errno));
    }
    return info;
}

std::int64_t mtime_ns(const struct stat& info) {
    return static_cast<std::int64_t>(info.st_mtimespec.tv_sec) * 1000000000 +
           info.st_mtimespec.tv_nsec;
}

bool directory_at(const std::filesystem::path& path) {
    std::error_code ignored;
    return std::filesystem::is_directory(path, ignored);
}

}  // namespace

std::string file_sha256(const std::filesystem::path& path) { return "sha256:" + file_digest(path); }

std::string payload_digest(const text::Value& payload) {
    return sha256_hex(text::dump_json(encode_stored_values(payload), text::JsonLayout::compact))
        .substr(0, 20);
}

std::string source_fingerprint(const std::filesystem::path& path) {
    const std::filesystem::path source = expand_user(path);
    const std::filesystem::path signature =
        resolve_path(directory_at(source) ? source / "config.json" : source);
    const struct stat info = stat_of(signature);
    text::Value file;
    file.set("path", text::Value::from_string(signature.string()));
    file.set("size", text::Value::from_integer(info.st_size));
    file.set("mtime_ns", text::Value::from_integer(mtime_ns(info)));
    text::Value payload;
    payload.set("source", std::move(file));
    return payload_digest(payload);
}

std::string artifact_fingerprint(const std::filesystem::path& path) {
    const std::filesystem::path source = expand_user(path);
    if (directory_at(source)) {
        return "source:" + source_fingerprint(source);
    }
    std::error_code error;
    if (!std::filesystem::is_regular_file(source, error)) {
        throw Error("artifact does not exist: " + source.string());
    }
    if (std::filesystem::is_symlink(source, error)) {
        const std::string name = resolve_path(source).filename().string();
        const bool blob =
            name.size() == 64 && name.find_first_not_of("0123456789abcdef") == std::string::npos;
        if (blob) {
            return "sha256:" + name;
        }
    }
    const struct stat info = stat_of(source);
    if (info.st_size <= kContentHashLimit) {
        return "sha256:" + file_digest(source);
    }
    text::Value file;
    file.set("device", text::Value::from_integer(info.st_dev));
    file.set("inode", text::Value::from_integer(info.st_ino));
    file.set("size", text::Value::from_integer(info.st_size));
    file.set("mtime_ns", text::Value::from_integer(mtime_ns(info)));
    text::Value payload;
    payload.set("file", std::move(file));
    return "local-file:" + payload_digest(payload);
}

std::string component_fingerprint(const std::filesystem::path& path) {
    std::filesystem::path signature = std::filesystem::absolute(path);
    std::error_code error;
    if (std::filesystem::is_directory(signature, error) &&
        !std::filesystem::exists(signature / "config.json", error)) {
        const std::filesystem::path folder = signature;
        signature = folder / "diffusion_pytorch_model.safetensors.index.json";
        if (!std::filesystem::exists(signature, error)) {
            signature = folder / "diffusion_pytorch_model.safetensors";
        }
    }
    return artifact_fingerprint(signature);
}

}  // namespace kinomtl::config
