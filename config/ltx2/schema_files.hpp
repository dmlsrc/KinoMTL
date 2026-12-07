// LTX-2's options (options.json), embedded at build time, which config/schema_reader.hpp reads
// beside the shared ones.
#pragma once

#include "config/schema_reader.hpp"

namespace kinomtl::config::ltx2 {

SchemaFiles schema_files();

}  // namespace kinomtl::config::ltx2
