// The receipts an LTX-2 run's log records of its generation.
#pragma once

#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {
struct RestartPlan;
}

namespace kinomtl::runner::ltx2 {

// The run's receipts: its generation metadata, with KinoMTL's version and its frame-0 marker; the
// components it read, each with a cheap fingerprint. An HDR run's hdr block: what its EXRs hold,
// its working signal and the recipe, an HDR conversion's facts from `conversion` (null for none,
// or where a run did not resolve them); a conversion's reference receipts follow, each stage's.
// A restart's `source` gives the saved run's layout before restart options change it.
text::Value generation_receipt(const kinomtl::ltx2::GenerateReport& report,
                               const kinomtl::ltx2::GenerateRequest& request,
                               const text::Value& effective,
                               kinomtl::ltx2::ModelGeneration generation,
                               const kinomtl::ltx2::HdrConversion* conversion = nullptr,
                               const config::ltx2::RestartPlan* source = nullptr);

}  // namespace kinomtl::runner::ltx2
