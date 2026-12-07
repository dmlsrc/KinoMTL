#include "config/ltx2/image_conditions.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <utility>

#include "config/user_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"
#include "kinomtl/text/unicode.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// What a frame position takes, as its refusals state it.
constexpr std::string_view kFrameTakes = "first, last or a signed frame number";
constexpr std::string_view kBiasTakes = "a number from -128 to 128";

bool all_digits(std::string_view text) noexcept {
    return !text.empty() && std::all_of(text.begin(), text.end(), text::ascii_digit);
}

// A decimal integer without its leading zeros.
std::string without_leading_zeros(std::string_view digits) {
    const std::size_t first = digits.find_first_not_of('0');
    return first == std::string_view::npos ? std::string("0") : std::string(digits.substr(first));
}

// The token the shorthand reads as a position, matched whole and in any case.
bool position_token(std::string_view text) {
    const std::string name = text::ascii_lower(text);
    return name == "first" || name == "last" ||
           all_digits(text.starts_with('-') || text.starts_with('+') ? text.substr(1) : text);
}

std::string_view member_name(std::string_view option) noexcept {
    constexpr std::pair<std::string_view, std::string_view> members[] = {
        {"--image-frame-index", "frame_index"},
        {"--image-strength", "strength"},
        {"--image-stage1-strength", "stage1_strength"},
        {"--image-stage2-strength", "stage2_strength"},
        {"--image-each-chunk", "each_chunk"},
        {"--no-image-each-chunk", "each_chunk"},
        {"--image-attention-bias", "attention_bias"}};
    for (const auto& [flag, member] : members) {
        if (option == flag) {
            return member;
        }
    }
    return {};
}

bool valid_bias(double value) { return value >= -128.0 && value <= 128.0; }

std::vector<double> bias_values(std::string_view option, std::string_view value) {
    std::vector<double> biases;
    if (value.empty()) {
        return biases;
    }
    for (const std::string_view part : text::split_commas(value)) {
        const auto bias = text::number_text(text::ascii_trim(part));
        if (!bias || !valid_bias(*bias)) {
            throw Error(std::string(option) +
                        " takes numbers from -128 to 128 separated by "
                        "commas, not " +
                        text::shown(value));
        }
        biases.push_back(*bias);
    }
    return biases;
}

// A strength refused as `option` refuses it: a strength flag takes a number from 0 to 1, and
// --image strengths from 0 to 1 among its suffixes.
[[noreturn]] void refuse_strength(std::string_view option, std::string_view text) {
    throw Error(std::string(option) + " takes " +
                (option == "--image" ? "strengths from 0 to 1" : "a number from 0 to 1") +
                ", not " + text::shown(text));
}

// A strength, a number from 0 to 1, given as `text`.
double admitted_strength(double value, std::string_view option, std::string_view text) {
    if (!(value >= 0.0 && value <= 1.0)) {
        refuse_strength(option, text);
    }
    return value;
}

// A strength's text, trimmed of ASCII's spaces, as std::from_chars reads a number.
double strength_text(std::string_view option, std::string_view text) {
    const std::optional<double> value = text::number_text(text::ascii_trim(text));
    if (!value) {
        refuse_strength(option, text);
    }
    return admitted_strength(*value, option, text);
}

}  // namespace

double ImageCondition::strength_for_stage(int stage) const {
    if (stage == 1) {
        return stage1_strength.value_or(strength);
    }
    if (stage == 2) {
        return stage2_strength.value_or(strength);
    }
    throw Error("LTX-2 condition stage must be 1 or 2, got " + std::to_string(stage));
}

std::string_view first_frame_mode_name(FirstFrameMode mode) noexcept {
    return mode == FirstFrameMode::guide ? "guide" : "anchor";
}

FirstFrameMode parse_first_frame_mode(std::string_view option, std::string_view text) {
    if (text == "anchor") {
        return FirstFrameMode::anchor;
    }
    if (text == "guide") {
        return FirstFrameMode::guide;
    }
    throw Error(std::string(option) + " takes anchor or guide, not " + std::string(text));
}

bool ImageConditions::member_flag(std::string_view option) noexcept {
    return !member_name(option).empty();
}

void ImageConditions::start(std::string_view text) {
    constexpr std::string_view kTakes =
        "PATH[@FRAME][:STRENGTH] or PATH[@FRAME]:STAGE1:STAGE2, strengths from 0 to 1";
    std::string_view remainder = text;
    std::vector<std::pair<double, std::string_view>> numbers;  // each strength and its text
    for (std::size_t colon = remainder.rfind(':'); colon != std::string_view::npos;
         colon = remainder.rfind(':')) {
        const std::string_view suffix = remainder.substr(colon + 1);
        const std::optional<double> number = text::number_text(text::ascii_trim(suffix));
        if (!number) {
            break;
        }
        numbers.emplace_back(*number, suffix);
        remainder = remainder.substr(0, colon);
    }
    std::reverse(numbers.begin(), numbers.end());
    const std::size_t at = remainder.rfind('@');
    const bool indexed = at != std::string_view::npos && position_token(remainder.substr(at + 1));
    const std::string_view path = indexed ? remainder.substr(0, at) : remainder;
    if (numbers.size() > 2 || path.empty()) {
        throw Error("--image takes " + std::string(kTakes) + ", not " + text::shown(text));
    }
    ImageCondition record;
    record.path = expand_user(std::string(path));
    std::vector<std::string> assigned = {"path"};
    if (indexed) {
        record.frame_index = std::string(remainder.substr(at + 1));
        check_frame_position(record.frame_index);
        assigned.emplace_back("frame_index");
    }
    if (numbers.size() == 1) {
        record.strength = admitted_strength(numbers[0].first, "--image", numbers[0].second);
        assigned.emplace_back("strength");
    } else if (numbers.size() == 2) {
        record.stage1_strength = admitted_strength(numbers[0].first, "--image", numbers[0].second);
        record.stage2_strength = admitted_strength(numbers[1].first, "--image", numbers[1].second);
        assigned.emplace_back("stage1_strength");
        assigned.emplace_back("stage2_strength");
    }
    records_.push_back(std::move(record));
    assigned_.push_back(std::move(assigned));
}

void ImageConditions::set_member(std::string_view option, std::string_view value) {
    if (records_.empty()) {
        throw Error(std::string(option) +
                    " sets a member of the latest --image, and none is given");
    }
    const std::string member(member_name(option));
    if (member.empty()) {
        throw Error(std::string(option) + " names no image member");
    }
    ImageCondition& record = records_.back();
    // The value is admitted first, then checked for a member already set.
    std::optional<double> strength;
    std::vector<double> biases;
    if (member == "frame_index") {
        try {
            check_frame_position(value);
        } catch (const Error&) {
            throw Error(std::string(option) + " takes " + std::string(kFrameTakes) + ", not " +
                        text::shown(value));
        }
    } else if (member == "attention_bias") {
        biases = bias_values(option, value);
    } else if (member == "each_chunk") {
        if (value != "true" && value != "false") {
            throw Error(std::string(option) + " takes true or false, not " + text::shown(value));
        }
    } else {
        strength = strength_text(option, value);
    }
    std::vector<std::string>& assigned = assigned_.back();
    if (std::find(assigned.begin(), assigned.end(), member) != assigned.end()) {
        throw Error(std::string(option) + " sets " + member + " twice for the latest --image");
    }
    assigned.push_back(member);
    if (member == "frame_index") {
        record.frame_index = std::string(value);
    } else if (member == "each_chunk") {
        record.each_chunk = value == "true";
    } else if (member == "attention_bias") {
        record.attention_bias = std::move(biases);
    } else if (member == "strength") {
        record.strength = *strength;
    } else if (member == "stage1_strength") {
        record.stage1_strength = *strength;
    } else {
        record.stage2_strength = *strength;
    }
}

void check_frame_position(std::string_view spec) {
    if (!position_token(text::ascii_trim(spec))) {
        throw Error("a frame position takes " + std::string(kFrameTakes) + ", not " +
                    text::shown(spec));
    }
    const std::string key = frame_position_key(spec);
    if (key.starts_with('-') && !text::integer_text(key)) {
        throw Error("image frame_index " + key + " is outside the signed 64-bit range");
    }
}

std::string frame_position_key(std::string_view spec) {
    const std::string name = text::ascii_lower(text::ascii_trim(spec));
    if (name == "first") {
        return "0";
    }
    if (name == "last") {
        return name;
    }
    const bool negative = name.starts_with('-');
    const std::string digits = without_leading_zeros(
        std::string_view(name).substr(negative || name.starts_with('+') ? 1 : 0));
    return negative && digits != "0" ? "-" + digits : digits;
}

std::int64_t resolve_frame_position(std::string_view spec, std::int64_t frames) {
    if (frames < 1) {
        throw Error("a frame position resolves against at least one frame");
    }
    check_frame_position(spec);
    const std::string key = frame_position_key(spec);
    if (key == "last") {
        return frames - 1;
    }
    if (key.starts_with('-')) {
        return *text::integer_text(key);
    }
    const std::string limit = std::to_string(frames);
    if (key.size() > limit.size() || (key.size() == limit.size() && key >= limit)) {
        throw Error("image frame_index " + key + " is outside " + limit + " frames");
    }
    return *text::integer_text(key);
}

std::vector<std::int64_t> resolve_frame_positions(std::span<const ImageCondition> images,
                                                  std::int64_t frames) {
    std::vector<std::int64_t> resolved;
    std::map<std::int64_t, std::string_view> clip_frames;
    for (const ImageCondition& image : images) {
        const bool local_last = image.each_chunk && frame_position_key(image.frame_index) == "last";
        const std::int64_t frame = resolve_frame_position(image.frame_index, frames);
        if (!image.each_chunk && frame >= 0) {
            const auto [earlier, inserted] = clip_frames.try_emplace(frame, image.frame_index);
            if (!inserted) {
                refuse_repeated_frame(std::to_string(frame), earlier->second, image.frame_index);
            }
        }
        resolved.push_back(local_last ? 0 : frame);
    }
    return resolved;
}

void refuse_repeated_frame(std::string_view frame, std::string_view earlier,
                           std::string_view later) {
    std::string message =
        "image frame_index " + std::string(frame) + " is conditioned more than once";
    if (text::ascii_lower(text::ascii_trim(earlier)) !=
        text::ascii_lower(text::ascii_trim(later))) {
        message += ": " + text::shown(earlier) + " and " + text::shown(later) +
                   " both name frame " + std::string(frame);
    }
    throw Error(message);
}

std::string describe_image(const ImageCondition& image, std::int64_t frames) {
    const std::string name = text::ascii_lower(text::ascii_trim(image.frame_index));
    std::string frame = image.frame_index;
    if (name == "first" || (name == "last" && !image.each_chunk)) {
        frame += " (" + std::to_string(resolve_frame_position(image.frame_index, frames)) + ")";
    }
    const double first = image.strength_for_stage(1);
    const double second = image.strength_for_stage(2);
    std::string strength;
    if (first == second) {
        strength = std::format("strength={:.6g}", first);
    } else {
        strength = std::format("strength={:.6g} (stage 1) / {:.6g} (stage 2)", first, second);
    }
    std::string description = image.path.string() + "; frame=" + frame;
    if (image.each_chunk) {
        description += " (each chunk)";
    }
    description += "; " + strength;
    if (!image.attention_bias.empty()) {
        std::vector<std::string> biases;
        for (const double bias : image.attention_bias) {
            biases.push_back(text::shortest(bias));
        }
        description += "; attention bias=" + text::join(biases, ", ");
    }
    return description;
}

using VKind = text::Value::Kind;

// frame_index: a TOML integer or integral float spelled as its string, then the frame position
// grammar.
std::string frame_index_text(const Admission& a, const text::Value& value,
                             const std::string& where) {
    constexpr std::string_view kTakes = "\"first\", \"last\" or a signed frame number";
    std::string text;
    if (value.is(VKind::integer)) {
        text = text::decimal(value.as_integer());
    } else if (value.is(VKind::real) && std::isfinite(value.as_real()) &&
               value.as_real() == std::floor(value.as_real())) {
        text = value.as_real() == 0.0 ? "0" : std::format("{:.0f}", value.as_real());
    } else if (value.is(VKind::string)) {
        text = value.as_string();
    } else {
        refuse_value(a, where, kTakes, value);
    }
    try {
        check_frame_position(text);
    } catch (const Error&) {
        refuse_value(a, where, kTakes, value);
    }
    return text;
}

void admit_record_member(const Admission& a, const GenerateField& field, std::string_view name,
                         const text::Value& member, const std::string& where) {
    if (field.type != FieldType::images) {
        throw Error("LTX-2 admits no record of " + field.path);
    }
    if (name == "path") {
        if (!member.is(VKind::string) || member.as_string().empty()) {
            refuse_value(a, where, "a path", member);
        }
        admit_leading_tilde(a, where, member);
    } else if (name == "frame_index") {
        frame_index_text(a, member, where);
    } else if (name == "each_chunk") {
        if (!member.is(VKind::boolean)) {
            refuse_value(a, where, "true or false", member);
        }
    } else if (name == "attention_bias") {
        if (!member.is(VKind::array)) {
            refuse_value(a, where, "an array of numbers from -128 to 128", member);
        }
        for (std::size_t i = 0; i < member.items().size(); ++i) {
            const auto& bias = member.items()[i];
            if ((!bias.is(VKind::integer) && !bias.is(VKind::real)) ||
                !valid_bias(bias.as_real())) {
                refuse_value(a, where + "[" + std::to_string(i) + "]", kBiasTakes, bias);
            }
        }
    } else if (name == "strength" || name == "stage1_strength" || name == "stage2_strength") {
        const bool number = member.is(VKind::integer) || member.is(VKind::real);
        if (!number || !(member.as_real() >= 0 && member.as_real() <= 1)) {
            refuse_value(a, where, "a number from 0 to 1", member);
        }
    } else {
        throw Error("LTX-2's image records take no member " + std::string(name));
    }
}

namespace {

// The images' records as a command line gives them, each with the members it set.
class ImageRecordReader final : public RecordReader {
   public:
    void read(std::string_view flag, std::string_view value) override {
        // A strength member's value is read before its record is.
        if (flag.ends_with("strength")) {
            strength_text(flag, value);
        }
        if (flag == "--image") {
            images_.start(value);
        } else {
            images_.set_member(flag, value);
        }
    }

    text::Value value() const override {
        std::vector<text::Value> items;
        for (std::size_t r = 0; r < images_.records().size(); ++r) {
            const ImageCondition& record = images_.records()[r];
            text::Value item;
            for (const std::string& member : images_.assigned()[r]) {
                if (member == "path") {
                    item.set("path", text::Value::from_string(record.path.string()));
                } else if (member == "frame_index") {
                    item.set("frame_index", text::Value::from_string(record.frame_index));
                } else if (member == "strength") {
                    item.set("strength", text::Value::from_real(record.strength));
                } else if (member == "stage1_strength") {
                    item.set("stage1_strength", text::Value::from_real(*record.stage1_strength));
                } else if (member == "stage2_strength") {
                    item.set("stage2_strength", text::Value::from_real(*record.stage2_strength));
                } else if (member == "each_chunk") {
                    item.set("each_chunk", text::Value::from_bool(record.each_chunk));
                } else if (member == "attention_bias") {
                    text::Value biases = text::Value::make_array();
                    for (const double bias : record.attention_bias) {
                        biases.items().push_back(text::Value::from_real(bias));
                    }
                    item.set("attention_bias", std::move(biases));
                }
            }
            items.push_back(std::move(item));
        }
        return text::Value::make_array(std::move(items));
    }

   private:
    ImageConditions images_;
};

}  // namespace

std::unique_ptr<RecordReader> record_reader(const GenerateField& field) {
    if (field.type == FieldType::images) {
        return std::make_unique<ImageRecordReader>();
    }
    return nullptr;
}

}  // namespace kinomtl::config::ltx2
