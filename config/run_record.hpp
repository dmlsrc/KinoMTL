// A run's log, STEM_run.json: kinomtl.run.v4, written whole when the run starts and again when it
// ends, completed or failed; and, kept beside it, the record a signal that ends the run puts in its
// place, aborted, with what the run had written by then.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "kinomtl/leftovers.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

// Now in UTC, in ISO 8601 to the microsecond, such as
// 2026-10-26T21:07:57.123456Z, always including six fractional digits.
std::string utc_timestamp();

// A run's phases and memory: each phase in the order it started, the phase it ran inside, its
// depth, total and unit, the units it completed with the time since the previous advance at each,
// its start and duration in seconds from the start of the record, and whether it ended; and the
// process's footprint at each phase's start and end and at each checkpoint, with its peak since
// the previous sample (footprint.hpp), each phase's peak the largest it saw while it ran. A phase
// started again while it runs ends first.
class RunTimings {
   public:
    using Clock = std::chrono::steady_clock;

    // Its start, and the footprint's interval begun afresh.
    RunTimings();

    void start(std::string_view phase, std::optional<std::int64_t> total = std::nullopt,
               std::string_view unit = "it");
    // Units of a running phase done; nothing for a phase that is not running.
    void advance(std::string_view phase, double units = 1.0);
    void end(std::string_view phase);
    // A sample of its own.
    void checkpoint(std::string_view label);

    // Called after each phase starts, advances and ends.
    std::function<void()> on_change;

    // Its timings: total_seconds and phases.
    text::Value timings() const;
    // Its memory, the footprint's: counter_source "process_footprint".
    text::Value memory() const;

   private:
    struct Phase {
        std::string name;
        std::optional<std::string> parent;
        std::int64_t depth = 0;
        std::optional<std::int64_t> total;
        std::string unit;
        double started = 0.0;
        double completed = 0.0;
        std::optional<double> ended;
        std::optional<double> last_advance;
        std::uint64_t peak = 0;
        std::vector<text::Value> advances;
    };

    double now() const;
    // The sample, or nullopt when it failed and was recorded as an error.
    std::optional<std::uint64_t> sample(std::string_view event, std::optional<std::string> phase,
                                        std::optional<std::string> label);

    Clock::time_point started_;
    std::vector<Phase> phases_;
    std::vector<std::size_t> stack_;  // the running phases, innermost last
    std::map<std::string, std::size_t, std::less<>> active_;
    std::vector<text::Value> samples_;
    std::vector<text::Value> errors_;
    std::uint64_t observed_peak_ = 0;
};

// A sidecar that could not be written, as a run log records one.
struct SidecarFailure {
    std::string artifact;
    std::filesystem::path path;
    std::string error;
};

// "Type: message" for a failure, Type the exception's class name without its namespace.
std::string failure_text(const std::exception& error);

class RunRecord {
   public:
    // Writes the started record at `path`: `start`'s members (model, argv,
    // configuration, effective_config, planned_outputs), with status
    // "started", started_at, updated_at, `timings` and `errors`; replacing a file there, its mode
    // kept. Beside it, in sight, PATH.aborted-HEX holds the aborted record that a signal moves
    // into place, and each record is written to PATH.partial-HEX first and renamed into place;
    // both are registered with `leftovers`, the program's host (kinomtl/leftovers.hpp). Throws
    // kinomtl::Error when it cannot.
    RunRecord(std::filesystem::path path, Leftovers* leftovers, text::Value start,
              const RunTimings& timings, const std::vector<SidecarFailure>& errors);
    RunRecord(const RunRecord&) = delete;
    RunRecord& operator=(const RunRecord&) = delete;
    // Removes the staged record and any partial one.
    ~RunRecord();

    // The aborted record a signal puts in place, status "aborted" with `fields` over the
    // started record's. Throws kinomtl::Error when it cannot be written.
    void stage_aborted(const text::Value& fields);
    // The run's end, status "completed" or "failed", with finished_at and `fields` over the
    // started record's: the staged record withdrawn first, so no signal replaces this one.
    // Throws kinomtl::Error when it cannot be written.
    void finish(std::string_view status, const text::Value& fields);

    const std::filesystem::path& path() const noexcept { return path_; }

   private:
    std::string text(std::string_view status, const text::Value& fields) const;
    void replace(const std::filesystem::path& target, const std::string& text) const;

    std::filesystem::path path_;
    text::Value payload_;
    const RunTimings& timings_;
    const std::vector<SidecarFailure>& errors_;
    std::filesystem::path staged_;   // the aborted record
    std::filesystem::path scratch_;  // where each record is written before it moves
    Leftover scratch_leftover_;
    Leftover staged_leftover_;
    Leftover move_;
};

}  // namespace kinomtl::config
