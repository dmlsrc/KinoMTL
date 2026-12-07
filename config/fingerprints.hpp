// Content and source identities, as a run log records them: the SHA-256 of a station the run
// wrote, and the cheap identity of a model file it read.
#pragma once

#include <filesystem>
#include <string>

#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

// file_sha256: "sha256:" and the SHA-256 of the file's bytes in lowercase hex. Throws
// kinomtl::Error when the file cannot be read.
std::string file_sha256(const std::filesystem::path& path);

// payload_digest: the first 20 hex digits of the SHA-256 of the payload's compact JSON, its keys
// sorted, Unicode in UTF-8 and byte strings tagged as serialization.hpp specifies.
std::string payload_digest(const text::Value& payload);

// source_fingerprint: payload_digest of {"source": {"path", "size", "mtime_ns"}} for the file, or
// for a directory its config.json, the path with a leading ~ expanded and every symbolic link
// resolved. Throws kinomtl::Error when that file cannot be read.
std::string source_fingerprint(const std::filesystem::path& path);

// artifact_fingerprint, with a leading ~ expanded: a directory as "source:" and its
// source_fingerprint; a symbolic link whose target's name is 64 lowercase hex digits, as Hugging
// Face's cache names a blob by its SHA-256, as "sha256:" and that name; a file of at most 16 MiB
// as its file_sha256; a larger one as "local-file:" and payload_digest of {"file": {"device",
// "inode", "size", "mtime_ns"}}, which a move on one volume keeps. Throws kinomtl::Error,
// "artifact does not exist: PATH", for a path that is neither a directory nor a file.
std::string artifact_fingerprint(const std::filesystem::path& path);

// component_fingerprint: a model component's source fingerprint as a run log records it, the
// artifact_fingerprint of its absolute path; for a Diffusers transformer folder without
// config.json, of its index, else of its one file. Throws as artifact_fingerprint does.
std::string component_fingerprint(const std::filesystem::path& path);

}  // namespace kinomtl::config
