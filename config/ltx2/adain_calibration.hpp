// AdaIN's calibration (adain.json, embedded at build time): the overdrive gauge's scale, the two
// encodings' channel means with their provenance; auto's floor and cap; anchored AdaIN's frozen
// texture estimate and gate, their coefficients and constants with their provenance and the
// SHA-256 of the file they were copied from, and its two caps; and for each refine, by
// the refiner that runs stage 2 and its steps, auto's target and the guard's warning level, the
// final's predicted reading from the start's (slope and offset), and the share of the reading each
// unit of region strength adds, each part marked measured or provisional, with the generation of
// the runs whose finals set them and what they rest on. Every calibration number is in that file:
// moving one is an edit of it.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::config::ltx2 {

// One refine's numbers: the refiner value --refiner names and its steps (1, or the distilled
// stage 2's 3); the generation of the runs that set them, a run of the other being out of
// calibration; auto's target and the guard's warning level, unset when none is known, whether
// they were measured; the final's predicted reading, offset + slope x the start's, whether that
// was measured; the region levels' share of the reading per unit of strength, whether it was
// measured; and what they rest on.
struct AdainRefineCalibration {
    std::string refiner;
    std::int64_t steps = 1;
    kinomtl::ltx2::ModelGeneration generation = kinomtl::ltx2::ModelGeneration::ltx25;
    double target = 0.6;
    std::optional<double> warning_level;
    bool levels_measured = false;
    double slope = 0.68;
    double offset = 0.10;
    bool prediction_measured = false;
    double region_share = 0.11;
    bool region_measured = false;
    std::string basis;
};

// The calibration whole: the gauge with its provenance; auto's floor and cap; the refines; and
// anchored AdaIN's frozen texture estimate and gate (kinomtl::ltx2::AdainTexture), with their
// provenance and the SHA-256 of the file their numbers were copied from.
struct AdainCalibrationData {
    std::string provenance;
    kinomtl::ltx2::DetailGauge gauge;
    double floor = 1.0;
    double cap = 4.0;
    std::vector<AdainRefineCalibration> refines;
    std::string anchored_provenance;
    std::string anchored_source;
    kinomtl::ltx2::AdainTexture texture;
};

// The calibration a data file `json` holds, read as adain_calibration reads the built-in one;
// `where` names the file in messages. Throws kinomtl::Error naming the entry: a missing or
// unknown key; a gauge of other than 128 finite means on each side, or two encodings with the same
// means; a floor or a cap outside 0 to 4, or a floor above the cap; an anchored texture estimate
// the kernels do not take (kinomtl::ltx2::adain_texture_problem), a window that is not an integer,
// or a source that is not 64 lowercase hexadecimal digits; a refine without a refiner value, with
// steps other than 1 or 3, given twice, of a generation other than "2.3" or "2.5", a target outside
// 0 to 1.5, a warning level that is not finite or null, a slope that is not above 0, a region share
// below 0, or a mark other than "measured" or "provisional".
AdainCalibrationData read_adain_calibration(std::string_view json, std::string_view where);

// The built-in calibration, read once; a file that does not read is a build's error, and throws as
// read_adain_calibration does.
const AdainCalibrationData& adain_calibration();

// The numbers of the refine `refiner` runs in `steps`; null when the calibration lists none.
const AdainRefineCalibration* adain_refine_calibration(std::string_view refiner,
                                                       std::int64_t steps);

}  // namespace kinomtl::config::ltx2
