#include <cstddef>
#include <span>

#include "config/schema_reader.hpp"

namespace kinomtl::config {

namespace {

// The file's bytes; #embed is a C23 directive that Clang takes in C++ too.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr unsigned char kSharedOptions[] = {
#embed "options.json"
};
#pragma clang diagnostic pop

}  // namespace

std::span<const std::byte> shared_options() { return std::as_bytes(std::span(kSharedOptions)); }

}  // namespace kinomtl::config
