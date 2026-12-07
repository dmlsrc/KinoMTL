#include "config/ltx2/tiling.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>

#include "config/admission.hpp"
#include "config/overrides.hpp"
#include "config/value_paths.hpp"

namespace kinomtl::config::ltx2 {

namespace {

constexpr std::string_view kGeometry[] = {"vae_temporal_tile_frames"_option,
                                          "vae_temporal_overlap_frames"_option};

bool geometry_present(const text::Value& root) {
    return std::any_of(std::begin(kGeometry), std::end(kGeometry),
                       [&](std::string_view path) { return value_at(root, path) != nullptr; });
}

std::optional<std::string> tiling_mode(const text::Value& root) {
    const text::Value* mode = value_at(root, "vae_tiling"_option);
    if (mode == nullptr || mode->is(VKind::null)) {
        return std::nullopt;
    }
    return mode->as_string();
}

void drop_inactive_geometry(text::Value& root) {
    const std::optional<std::string> mode = tiling_mode(root);
    if (mode && (*mode == "auto" || *mode == "single")) {
        for (const std::string_view path : kGeometry) {
            erase_at(root, path);
        }
    }
}

}  // namespace

// source: a tile value alone means custom; beside auto or single, a tile size contradicts it.
void tiling_input_rule(const Admission& a, text::Value& layer) {
    if (!geometry_present(layer)) {
        return;
    }
    const std::optional<std::string> mode = tiling_mode(layer);
    if (!mode) {
        set_at(layer, "vae_tiling"_option, text::Value::from_string("custom"));
        return;
    }
    if ((*mode == "auto" || *mode == "single") &&
        value_at(layer, "vae_temporal_tile_frames"_option) != nullptr) {
        fail(a, "a tile size needs vae_tiling = \"custom\"");
    }
}

void drop_inactive_tiling(text::Value& values) { drop_inactive_geometry(values); }

// after implications: tile values without a mode select custom; auto and single drop them.
void tiling_selection(text::Value& layer) {
    if (value_at(layer, "vae_tiling"_option) == nullptr && !geometry_present(layer)) {
        return;
    }
    if (!tiling_mode(layer) && geometry_present(layer)) {
        set_at(layer, "vae_tiling"_option, text::Value::from_string("custom"));
        return;
    }
    drop_inactive_geometry(layer);
}

}  // namespace kinomtl::config::ltx2
