#include "config/ltx2/resource_only.hpp"

#include "config/generate_config.hpp"
#include "config/restart_selection.hpp"
#include "config/value_paths.hpp"

namespace kinomtl::config::ltx2 {

bool generation_requested(const Model& model, const text::Value& effective, bool restart) {
    const text::Value prompt = value_or_default(model, effective, "prompt"_option);
    const text::Value unconditional =
        value_or_default(model, effective, "prompt_unconditional"_option);
    return (prompt.is(VKind::string) && !prompt.as_string().empty()) ||
           (unconditional.is(VKind::boolean) && unconditional.as_bool()) || restart ||
           given(effective, "text_conditioning"_option) != nullptr;
}

void refuse_resource_only_work(const Model& model, const text::Value& effective, bool restart) {
    const text::Value dry_run = value_or_default(model, effective, "dry_run"_option);
    if (dry_run.is(VKind::boolean) && dry_run.as_bool() &&
        generation_requested(model, effective, restart)) {
        throw ConfigError("Resource-only operations cannot be combined with generation or restart");
    }
}

}  // namespace kinomtl::config::ltx2
