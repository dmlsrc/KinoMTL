#include "config/ltx2/adain_calibration.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>

#include "config/json_data.hpp"
#include "kinomtl/text/json.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// The file's bytes; #embed is a C23 directive that Clang takes in C++ too.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr unsigned char kCalibration[] = {
#embed "adain.json"
};
#pragma clang diagnostic pop

using Kind = text::JsonValue::Kind;

// The latent channels the gauge reads.
constexpr std::size_t kChannels = 128;

double number_of(const text::JsonValue& value, const DataWhere& where) {
    if ((!value.is(Kind::integer) && !value.is(Kind::real)) || !std::isfinite(value.real())) {
        where.fail("not a finite number");
    }
    return value.real();
}

const std::string& text_of(const text::JsonValue& value, const DataWhere& where) {
    if (!value.is(Kind::string) || value.string().empty()) {
        where.fail("not a nonempty string");
    }
    return value.string();
}

std::vector<double> means_of(const text::JsonValue& value, const DataWhere& where) {
    if (!value.is(Kind::array) || value.array().size() != kChannels) {
        where.fail("not an array of " + std::to_string(kChannels) + " channel means");
    }
    std::vector<double> out;
    for (std::size_t c = 0; c < kChannels; ++c) {
        out.push_back(number_of(value.array()[c], where.at("channel " + std::to_string(c))));
    }
    return out;
}

// "measured" or "provisional", as true or false.
bool measured(const text::JsonValue& value, const DataWhere& where) {
    const std::string& mark = text_of(value, where);
    if (mark != "measured" && mark != "provisional") {
        where.fail("not \"measured\" or \"provisional\"");
    }
    return mark == "measured";
}

// A float the file gives as a finite number.
float float_of(const text::JsonValue& value, const DataWhere& where) {
    return static_cast<float>(number_of(value, where));
}

// A window the file gives as an integer.
std::int64_t window_of(const text::JsonValue& value, const DataWhere& where) {
    if (!value.is(Kind::integer)) {
        where.fail("not an integer");
    }
    return static_cast<std::int64_t>(value.integer());
}

// Anchored AdaIN's section: its provenance, source, texture estimate, gate and caps.
void read_anchored(const text::JsonValue& anchored, const DataWhere& where,
                   AdainCalibrationData& data) {
    check_data_keys(
        anchored, where,
        {"provenance", "source_sha256", "texture", "gate", "texture_cap", "background_auto_cap"});
    data.anchored_provenance = text_of(*anchored.find("provenance"), where.at("provenance"));
    data.anchored_source = text_of(*anchored.find("source_sha256"), where.at("source_sha256"));
    if (data.anchored_source.size() != 64 ||
        data.anchored_source.find_first_not_of("0123456789abcdef") != std::string::npos) {
        where.at("source_sha256").fail("not 64 lowercase hexadecimal digits");
    }
    kinomtl::ltx2::AdainTexture& t = data.texture;
    const text::JsonValue& texture = *anchored.find("texture");
    const DataWhere texture_at = where.at("texture");
    check_data_keys(texture, texture_at,
                    {"coefficients", "bias", "square_scale", "square_cap", "box_window",
                     "logit_low", "logit_high", "floor"});
    const text::JsonValue& coefficients = *texture.find("coefficients");
    if (!coefficients.is(Kind::array)) {
        texture_at.at("coefficients").fail("not an array");
    }
    t.coefficients.clear();
    for (std::size_t i = 0; i < coefficients.array().size(); ++i) {
        t.coefficients.push_back(
            float_of(coefficients.array()[i], texture_at.at("coefficient " + std::to_string(i))));
    }
    t.bias = float_of(*texture.find("bias"), texture_at.at("bias"));
    t.square_scale = float_of(*texture.find("square_scale"), texture_at.at("square_scale"));
    t.square_cap = float_of(*texture.find("square_cap"), texture_at.at("square_cap"));
    t.box_window = window_of(*texture.find("box_window"), texture_at.at("box_window"));
    t.logit_low = float_of(*texture.find("logit_low"), texture_at.at("logit_low"));
    t.logit_high = float_of(*texture.find("logit_high"), texture_at.at("logit_high"));
    t.floor = float_of(*texture.find("floor"), texture_at.at("floor"));
    const text::JsonValue& gate = *anchored.find("gate");
    const DataWhere gate_at = where.at("gate");
    check_data_keys(gate, gate_at,
                    {"luma_scale", "ramp_low", "ramp_high", "support_window", "support_low",
                     "support_high", "persistence_window"});
    t.luma_scale = float_of(*gate.find("luma_scale"), gate_at.at("luma_scale"));
    t.ramp_low = float_of(*gate.find("ramp_low"), gate_at.at("ramp_low"));
    t.ramp_high = float_of(*gate.find("ramp_high"), gate_at.at("ramp_high"));
    t.support_window = window_of(*gate.find("support_window"), gate_at.at("support_window"));
    t.support_low = float_of(*gate.find("support_low"), gate_at.at("support_low"));
    t.support_high = float_of(*gate.find("support_high"), gate_at.at("support_high"));
    t.persistence_window =
        window_of(*gate.find("persistence_window"), gate_at.at("persistence_window"));
    t.texture_cap = number_of(*anchored.find("texture_cap"), where.at("texture_cap"));
    t.background_auto_cap =
        number_of(*anchored.find("background_auto_cap"), where.at("background_auto_cap"));
    if (const std::string problem = kinomtl::ltx2::adain_texture_problem(t); !problem.empty()) {
        where.fail("not a texture estimate the kernels take: " + problem);
    }
}

AdainRefineCalibration refine_of(const text::JsonValue& entry, const DataWhere& where) {
    check_data_keys(entry, where,
                    {"refiner", "steps", "generation", "target", "warning_level", "levels", "slope",
                     "offset", "prediction", "region_share", "region", "basis"});
    AdainRefineCalibration refine;
    refine.refiner = text_of(*entry.find("refiner"), where.at("refiner"));
    const DataWhere here = where.at(refine.refiner);
    const text::JsonValue& steps = *entry.find("steps");
    if (!steps.is(Kind::integer) || (steps.integer() != 1 && steps.integer() != 3)) {
        here.at("steps").fail("not 1 or 3");
    }
    refine.steps = steps.integer();
    const std::string& generation = text_of(*entry.find("generation"), here.at("generation"));
    if (generation != "2.3" && generation != "2.5") {
        here.at("generation").fail("not \"2.3\" or \"2.5\"");
    }
    refine.generation = generation == "2.3" ? kinomtl::ltx2::ModelGeneration::ltx23
                                            : kinomtl::ltx2::ModelGeneration::ltx25;
    refine.target = number_of(*entry.find("target"), here.at("target"));
    if (refine.target < 0.0 || refine.target > 1.5) {
        here.at("target").fail("not a gauge level from 0 to 1.5");
    }
    if (const text::JsonValue& level = *entry.find("warning_level"); !level.is(Kind::null)) {
        refine.warning_level = number_of(level, here.at("warning_level"));
    }
    refine.levels_measured = measured(*entry.find("levels"), here.at("levels"));
    refine.slope = number_of(*entry.find("slope"), here.at("slope"));
    if (!(refine.slope > 0.0)) {
        here.at("slope").fail("not above 0");
    }
    refine.offset = number_of(*entry.find("offset"), here.at("offset"));
    refine.prediction_measured = measured(*entry.find("prediction"), here.at("prediction"));
    refine.region_share = number_of(*entry.find("region_share"), here.at("region_share"));
    if (refine.region_share < 0.0) {
        here.at("region_share").fail("below 0");
    }
    refine.region_measured = measured(*entry.find("region"), here.at("region"));
    refine.basis = text_of(*entry.find("basis"), here.at("basis"));
    return refine;
}

}  // namespace

AdainCalibrationData read_adain_calibration(std::string_view json, std::string_view where) {
    const DataWhere file{std::string(where)};
    const text::JsonValue root = text::parse_json(std::as_bytes(std::span(json)));
    check_data_keys(root, file, {"gauge", "auto", "anchored", "refiners"});
    AdainCalibrationData data;
    const text::JsonValue& gauge = *root.find("gauge");
    check_data_keys(gauge, file.at("gauge"), {"provenance", "full", "half"});
    data.provenance = text_of(*gauge.find("provenance"), file.at("gauge, provenance"));
    data.gauge.full = means_of(*gauge.find("full"), file.at("gauge, full"));
    data.gauge.half = means_of(*gauge.find("half"), file.at("gauge, half"));
    if (data.gauge.full == data.gauge.half) {
        file.at("gauge").fail("the two encodings have the same means, which give no direction");
    }
    const text::JsonValue& automatic = *root.find("auto");
    check_data_keys(automatic, file.at("auto"), {"floor", "cap"});
    data.floor = number_of(*automatic.find("floor"), file.at("auto, floor"));
    data.cap = number_of(*automatic.find("cap"), file.at("auto, cap"));
    if (data.floor < 0.0 || data.cap > 4.0 || data.floor > data.cap) {
        file.at("auto").fail("its floor and cap are not from 0 to 4, the floor at most the cap");
    }
    read_anchored(*root.find("anchored"), file.at("anchored"), data);
    const text::JsonValue& refines = *root.find("refiners");
    if (!refines.is(Kind::array)) {
        file.at("refiners").fail("not an array");
    }
    std::set<std::pair<std::string, std::int64_t>> seen;
    for (std::size_t i = 0; i < refines.array().size(); ++i) {
        AdainRefineCalibration refine =
            refine_of(refines.array()[i], file.at("refiners[" + std::to_string(i) + "]"));
        if (!seen.insert({refine.refiner, refine.steps}).second) {
            file.fail("the refine of " + refine.refiner + " in " + std::to_string(refine.steps) +
                      " steps is given twice");
        }
        data.refines.push_back(std::move(refine));
    }
    return data;
}

const AdainCalibrationData& adain_calibration() {
    static const AdainCalibrationData data = read_adain_calibration(
        std::string_view(reinterpret_cast<const char*>(kCalibration), sizeof(kCalibration)),
        "LTX-2's AdaIN calibration (adain.json)");
    return data;
}

const AdainRefineCalibration* adain_refine_calibration(std::string_view refiner,
                                                       std::int64_t steps) {
    for (const AdainRefineCalibration& refine : adain_calibration().refines) {
        if (refine.refiner == refiner && refine.steps == steps) {
            return &refine;
        }
    }
    return nullptr;
}

}  // namespace kinomtl::config::ltx2
