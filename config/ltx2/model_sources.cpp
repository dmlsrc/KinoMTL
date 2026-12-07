#include "config/ltx2/model_sources.hpp"

#include "config/value_paths.hpp"

namespace kinomtl::config::ltx2 {

namespace {

constexpr std::string_view kModelSources[] = {
    "weights_path"_option,      "spatial_upscaler_path"_option, "transformer_path"_option,
    "text_encoder_path"_option, "video_vae_path"_option,        "audio_vae_path"_option,
    "duration_head_path"_option};

}  // namespace

// after implications: a model generation clears the sources its layer does not name; a video
// VAE kind its VAE path; a monolithic checkpoint the split transformer and the other way round.
void source_selection(text::Value& layer) {
    const auto set_here = [&](std::string_view path) {
        const text::Value* v = value_at(layer, path);
        return v != nullptr && !v->is(VKind::null);
    };
    const auto present = [&](std::string_view path) { return value_at(layer, path) != nullptr; };
    std::vector<std::string_view> clears;
    if (set_here("video_vae"_option) && !present("video_vae_path"_option)) {
        clears.push_back("video_vae_path"_option);
    }
    if (set_here("model_generation"_option)) {
        for (const std::string_view source : kModelSources) {
            if (!present(source)) {
                clears.push_back(source);
            }
        }
    }
    const bool monolithic = set_here("weights_path"_option);
    const bool split = set_here("transformer_path"_option);
    if (monolithic != split) {
        clears.push_back(monolithic ? "transformer_path"_option : "weights_path"_option);
    }
    for (const std::string_view path : clears) {
        set_at(layer, path, text::Value::make_null());
    }
}

}  // namespace kinomtl::config::ltx2
