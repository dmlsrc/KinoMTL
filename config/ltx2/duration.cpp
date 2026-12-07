#include "config/ltx2/duration.hpp"

#include <algorithm>
#include <cmath>

#include "config/generate_config.hpp"
#include "config/ltx2/binding.hpp"
#include "config/overrides.hpp"
#include "config/value_paths.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// The frames a run takes when none are given and the duration head does not choose them.
constexpr std::int64_t kDefaultFrames = 121;

}  // namespace

// after implications: frames against duration and auto_duration. An auto_duration of false stays
// for automatic_duration_selection, which reads the layers below.
void duration_selection(text::Value& layer) {
    if (const text::Value* automatic = value_at(layer, "auto_duration"_option)) {
        if (!automatic->is(VKind::boolean)) {
            throw ConfigError("auto_duration must be a boolean");
        }
        if (automatic->as_bool()) {
            erase_at(layer, "auto_duration"_option);
            std::vector<std::string> conflicts;
            for (const std::string_view path : {"frames"_option, "duration"_option}) {
                if (value_at(layer, path) != nullptr) {
                    conflicts.emplace_back(path);
                }
            }
            if (!conflicts.empty()) {
                throw ConfigError("auto_duration cannot be combined with " +
                                  text::join(conflicts, " and ") +
                                  " in the same configuration layer");
            }
            set_at(layer, "frames"_option, text::Value::make_null());
            set_at(layer, "duration"_option, text::Value::make_null());
            return;
        }
    }
    const text::Value* frames = value_at(layer, "frames"_option);
    const text::Value* duration = value_at(layer, "duration"_option);
    if (frames != nullptr && !frames->is(VKind::null) && duration != nullptr &&
        !duration->is(VKind::null)) {
        throw ConfigError("frames and duration cannot be combined in the same configuration layer");
    }
    if (frames != nullptr && duration == nullptr) {
        set_at(layer, "duration"_option, text::Value::make_null());
    }
}

void automatic_duration_selection(text::Value& layer, const text::Value* below) {
    if (value_at(layer, "auto_duration"_option) == nullptr) {
        return;
    }
    erase_at(layer, "auto_duration"_option);
    if (value_at(layer, "frames"_option) != nullptr ||
        value_at(layer, "duration"_option) != nullptr || below == nullptr ||
        resolved_frames(*below)) {
        return;
    }
    set_at(layer, "frames"_option, text::Value::from_integer(kDefaultFrames));
    set_at(layer, "duration"_option, text::Value::make_null());
}

void duration_serialization(text::Value& values) {
    if (given(values, "frames"_option) != nullptr && given(values, "duration"_option) != nullptr) {
        erase_at(values, "frames"_option);
    }
    const text::Value* frames = value_at(values, "frames"_option);
    const text::Value* duration = value_at(values, "duration"_option);
    if (frames != nullptr && frames->is(VKind::null) && duration != nullptr &&
        duration->is(VKind::null)) {
        erase_at(values, "frames"_option);
        erase_at(values, "duration"_option);
        set_at(values, "auto_duration"_option, text::Value::from_bool(true));
    }
}

void drop_inactive_duration_bounds(text::Value& values) {
    if (resolved_frames(values)) {
        erase_at(values, "auto_duration_min"_option);
        erase_at(values, "auto_duration_max"_option);
    }
}

std::optional<std::pair<std::string, text::Value>> consumed_source(const text::Value& effective,
                                                                   std::string_view path) {
    if (path != "auto_duration"_option) {
        return std::nullopt;
    }
    const text::Value* frames = value_at(effective, "frames"_option);
    const text::Value* duration = value_at(effective, "duration"_option);
    if (frames != nullptr && frames->is(VKind::null) && duration != nullptr &&
        duration->is(VKind::null)) {
        return std::pair<std::string, text::Value>("frames"_option, text::Value::from_bool(true));
    }
    return std::nullopt;
}

std::int64_t covering_frames(double seconds, FrameRate rate) {
    const double fps = static_cast<double>(rate.numerator) / static_cast<double>(rate.denominator);
    const auto covered = static_cast<std::int64_t>(std::ceil(seconds * fps));
    return ((std::max<std::int64_t>(1, covered) - 1 + 7) / 8) * 8 + 1;
}

// The frames a request resolves to: the 8k + 1 that cover its duration, which wins over frames a
// lower layer gave, else its frames, else the default; none when the duration head would choose
// them.
std::optional<std::int64_t> resolved_frames(const text::Value& values) {
    if (const text::Value* duration = given(values, "duration"_option)) {
        const FrameRate rate = given(values, "fps"_option) != nullptr
                                   ? rate_of(*given(values, "fps"_option))
                                   : FrameRate{24, 1};
        return covering_frames(duration->as_real(), rate);
    }
    if (const text::Value* frames = given(values, "frames"_option)) {
        return static_cast<std::int64_t>(frames->as_integer());
    }
    const text::Value* frames = value_at(values, "frames"_option);
    if (frames != nullptr && frames->is(VKind::null)) {
        return std::nullopt;
    }
    return kDefaultFrames;
}

}  // namespace kinomtl::config::ltx2
