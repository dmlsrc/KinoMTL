// An LTX-2 run's log: the started record, then the completed or failed one; between them, the
// aborted record a signal puts in place, refreshed as each phase starts, advances and ends
// (config/run_record.hpp). And the run's report, as the log keeps its values and as the console
// log's DEBUG lines show it.
#pragma once

#include <exception>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli/progress.hpp"
#include "config/output_paths.hpp"
#include "config/run_record.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/text/value.hpp"
#include "runner/ltx2/plan.hpp"

namespace kinomtl::runner::ltx2 {

// The report's measurements, shared by the run record and the console's DEBUG report.
text::Value report_value(const kinomtl::ltx2::GenerateReport& report,
                         const kinomtl::ltx2::GenerateRequest& request);

// The started record's members: the model, the command line, the configuration and
// the effective configuration, the outputs planned and a restart's record.
text::Value started_values(std::span<const std::string_view> arguments, text::Value configuration,
                           text::Value effective, const Named& planned,
                           const std::optional<text::Value>& restart);

// A run's log while the run goes: what each record lists, the stations written so far each
// fingerprinted once.
class RunLog {
   public:
    // The log of the run that `request` asks for, its outputs in `bundle`: the outputs it planned
    // and in `errors` the sidecars that could not be written. A
    // failure to write the log is a warning on `console`, and the run goes on without it.
    RunLog(cli::ProgressLog& console, const config::RunTimings& timings,
           const kinomtl::ltx2::GenerateRequest& request, const config::OutputBundle& bundle,
           const Named& planned, std::vector<config::SidecarFailure>& errors);

    // The started record, with `start`'s members (started_values), and the first aborted record.
    void start(text::Value start, Leftovers* leftovers);
    // The aborted record, refreshed; its first failure a warning.
    void stage_aborted();
    void record_adapter(const kinomtl::ltx2::AdapterReceipt& receipt);
    // The failed record, with the failure that stopped the run.
    void failed(const std::exception& failure);
    // The completed record: its outputs (the video, the stations, each execution sidecar planned
    // and written, the WAV, the PNGs with their manifest; KinoMTL's frames file), the report's
    // values and the generation's receipt (receipts.hpp), from the effective configuration, the
    // model's generation, an HDR conversion's recipe, and a restart's source layout. Returns the
    // written outputs even when the run log is disabled.
    Named completed(const kinomtl::ltx2::GenerateReport& report, const text::Value& effective,
                    kinomtl::ltx2::ModelGeneration generation,
                    const kinomtl::ltx2::HdrConversion* conversion = nullptr,
                    const config::ltx2::RestartPlan* source = nullptr);

   private:
    // The stations written so far, each fingerprinted once.
    void fingerprint_stations();
    bool failed_sidecar(std::string_view artifact) const;
    // Every state uses the same output inventory. PNGs are complete when their manifest exists.
    Named written_outputs() const;
    // The PNG sequence an unfinished run left as a partial with its whole frames, if this run
    // made it: the record's incomplete_outputs.
    Named incomplete_outputs() const;
    text::Value fields(const Named& outputs, const std::string* error = nullptr);
    void finish(std::string_view status, const text::Value& values);

    cli::ProgressLog& console_;
    const config::RunTimings& timings_;
    const kinomtl::ltx2::GenerateRequest& request_;
    const config::OutputBundle& bundle_;
    const Named& planned_;
    std::vector<config::SidecarFailure>& errors_;
    std::optional<config::RunRecord> record_;
    bool abort_warned_ = false;
    std::map<std::string, std::string> fingerprints_;
    // Partial PNG directories that were there before this run, and so are not its.
    std::set<std::filesystem::path> earlier_partials_;
    std::map<std::string, std::string> fingerprint_errors_;
    text::Value adapters_ = text::Value::make_array();
};

}  // namespace kinomtl::runner::ltx2
