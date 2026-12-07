// LTX-2's model sources rule: a model generation against the source paths, the one given in a
// layer clearing the other's lower values.
#pragma once

#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// after implications: a model generation clears the sources its layer does not name; a video
// VAE kind its VAE path; a monolithic checkpoint the split transformer and the other way round.
void source_selection(text::Value& layer);

}  // namespace kinomtl::config::ltx2
