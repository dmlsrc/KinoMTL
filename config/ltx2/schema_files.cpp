#include "config/ltx2/schema_files.hpp"

#include <cstddef>
#include <span>

namespace kinomtl::config::ltx2 {

namespace {

// The files' bytes; #embed is a C23 directive that Clang takes in C++ too.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr unsigned char kOptions[] = {
#embed "options.json"
};
#pragma clang diagnostic pop

}  // namespace

SchemaFiles schema_files() { return {"LTX-2", std::as_bytes(std::span(kOptions))}; }

}  // namespace kinomtl::config::ltx2
