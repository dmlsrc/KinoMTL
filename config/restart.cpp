#include "config/restart.hpp"

#include <fcntl.h>

#include <cerrno>
#include <cstring>
#include <span>
#include <utility>

#include "config/generate_config.hpp"
#include "config/model.hpp"
#include "config/serialization.hpp"
#include "config/user_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::config {

namespace {

using text::Value;
using VKind = text::Value::Kind;

}  // namespace

const text::Value& restart_object(const text::Value* value, std::string_view label,
                                  const std::filesystem::path& source) {
    if (value == nullptr || !value->is(VKind::table)) {
        throw ConfigError("restart run " + source.string() + ": " + std::string(label) +
                          " must be an object");
    }
    return *value;
}

RestartRunLog read_restart_run(const std::filesystem::path& run, const Model& model,
                               const std::function<void(const text::Value&)>& admit) {
    RestartRunLog log;
    log.source = absolute_path(expand_user(run));
    const std::string where = log.source.string();

    // Standard JSON first, then the format, before interpreting any byte tags.
    const std::expected<std::string, std::error_code> bytes = read_whole_file(log.source);
    if (!bytes) {
        throw ConfigError("cannot read restart run " + where + ": " + bytes.error().message());
    }
    try {
        log.payload = text::from_json(text::parse_json(std::as_bytes(std::span(*bytes))));
    } catch (const Error& e) {
        throw ConfigError("invalid restart run JSON " + where + ": " + e.what() +
                          "; restart older logs with the build that wrote them");
    }
    if (!log.payload.is(VKind::table)) {
        throw ConfigError("restart run " + where + ": root must be an object");
    }

    const text::Value* run_format = log.payload.find("format");
    if (run_format == nullptr || !run_format->is(VKind::string) ||
        run_format->as_string() != kRunFormat) {
        throw ConfigError(where + ": unsupported run format; expected " + std::string(kRunFormat) +
                          "; restart it with the build that wrote it");
    }
    try {
        log.payload = decode_stored_values(std::move(log.payload));
    } catch (const Error& e) {
        throw ConfigError(where + ": " + e.what());
    }
    const text::Value* saved_model = log.payload.find("model");
    if (saved_model == nullptr || !saved_model->is(VKind::string) ||
        saved_model->as_string().empty()) {
        throw ConfigError("restart run " + where + ": model must be a nonempty string");
    }
    if (saved_model->as_string() != model.name()) {
        throw ConfigError("source model " + text::shown_quoted(saved_model->as_string()) +
                          " cannot restart as " + text::shown_quoted(model.name()));
    }
    log.values = restart_object(log.payload.find("configuration"), "configuration", log.source);
    admit(log.values);
    log.outputs = restart_object(log.payload.find("outputs"), "outputs", log.source);
    return log;
}

}  // namespace kinomtl::config
