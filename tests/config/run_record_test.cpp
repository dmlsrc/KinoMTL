// A run's log (run_record.hpp): UTC times as YYYY-MM-DDTHH:MM:SS[.ffffff]+00:00; a failure as
// "Type: message"; phases nested, restarted and left running, each advance's units and time; the
// footprint at each phase's edges with its peak since the previous sample, a phase's peak its own
// and not an earlier one's; and the record itself: started, replacing a file there; its aborted
// copy staged beside it; completed or failed with its fields, the old file's mode kept; and refused
// in a directory it cannot write. What a signal does with it is the command line's
// (tests/cli/signal_cleanup_test.cpp).
#include "config/run_record.hpp"

#include <fcntl.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "config/generate_config.hpp"
#include "config/serialization.hpp"
#include "engine/runtime/process.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/value.hpp"
#include "kinomtl/text/write.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using text::Value;
namespace fs = std::filesystem;

using test::beside;
using test::read_json;

std::string status_of(const fs::path& path) { return read_json(path).find("status")->string(); }

text::Value start_payload() {
    text::Value start;
    start.set("model", text::Value::from_string("ltx2"));
    start.set("path_bytes", text::Value::from_string("a\xff"));
    start.set("literal_escape", text::Value::from_string("a\\xff"));
    return start;
}

void check_text() {
    const std::string now = config::utc_timestamp();
    const bool shaped = now.size() == 27 && now[4] == '-' && now[7] == '-' && now[10] == 'T' &&
                        now[13] == ':' && now[16] == ':' && now[19] == '.' && now.ends_with('Z');
    KINOMTL_EXPECT(shaped, "a UTC time as YYYY-MM-DDTHH:MM:SS.ffffffZ: " + now);
    KINOMTL_EXPECT(config::failure_text(Error("no file")) == "Error: no file" &&
                       failure_text(config::ConfigError("bad")) == "ConfigError: bad" &&
                       config::failure_text(std::runtime_error("x")) == "runtime_error: x",
                   "a failure as its class without the namespace and its message");
}

// `bytes` of pages, touched, unmapped when the caller lets them go. Volatile stores commit the
// pages, so the footprint assertions keep measuring the same allocation.
runtime::Pages touched(std::size_t bytes) {
    runtime::Pages pages = runtime::allocate_pages(bytes);
    const std::span<std::byte> allocation = pages.bytes();
    for (std::size_t i = 0; i < allocation.size(); i += 16384) {
        static_cast<volatile std::byte&>(allocation[i]) = std::byte{1};
    }
    return pages;
}

void check_timings() {
    config::RunTimings timings;
    int changes = 0;
    timings.on_change = [&] { ++changes; };
    timings.start("outer");
    timings.start("stage", 3, "step");
    timings.advance("stage");
    timings.advance("stage", 2.0);
    timings.advance("missing");  // not running: nothing
    timings.end("stage");
    constexpr std::size_t big = 256u << 20;
    timings.start("heavy");
    {
        const runtime::Pages pages = touched(big);
        timings.end("heavy");
    }
    timings.start("light");
    timings.end("light");
    timings.start("again");
    timings.start("again");  // a running phase started again ends first
    timings.checkpoint("done");
    const text::Value record = timings.timings();
    const auto& phases = record.find("phases")->items();
    KINOMTL_EXPECT(phases.size() == 6, "six phases, in the order they started");
    const auto field = [&](std::size_t i, const char* key) { return phases[i].find(key); };
    KINOMTL_EXPECT(field(0, "phase")->as_string() == "outer" &&
                       field(0, "parent_phase")->is(text::Value::Kind::null) &&
                       field(0, "depth")->as_integer() == 0 &&
                       field(0, "total")->is(text::Value::Kind::null) &&
                       field(0, "unit")->as_string() == "it" &&
                       field(0, "status")->as_string() == "active" &&
                       field(0, "advances") == nullptr,
                   "a running phase without advances");
    KINOMTL_EXPECT(
        field(1, "parent_phase")->as_string() == "outer" && field(1, "depth")->as_integer() == 1 &&
            field(1, "total")->as_integer() == 3 && field(1, "unit")->as_string() == "step" &&
            field(1, "completed")->as_real() == 3.0 &&
            field(1, "status")->as_string() == "completed",
        "a nested phase with its total, unit and units done");
    const auto& advances = field(1, "advances")->items();
    KINOMTL_EXPECT(advances.size() == 2 && advances[0].find("advance")->as_real() == 1.0 &&
                       advances[0].find("completed")->as_real() == 1.0 &&
                       advances[1].find("advance")->as_real() == 2.0 &&
                       advances[1].find("completed")->as_real() == 3.0 &&
                       advances[1].find("duration_seconds")->as_real() >= 0.0,
                   "each advance with its units, the total done and the time since the last");
    KINOMTL_EXPECT(field(4, "status")->as_string() == "completed" &&
                       field(5, "phase")->as_string() == "again" &&
                       field(5, "status")->as_string() == "active",
                   "a phase started again ends, and the new one runs");
    KINOMTL_EXPECT(changes == 11,
                   "on_change follows each start, advance and end, not a restart's own end nor "
                   "an advance of no running phase: " +
                       std::to_string(changes));
    const text::Value memory = timings.memory();
    KINOMTL_EXPECT(memory.find("counter_source")->as_string() == "process_footprint" &&
                       memory.find("peak_reset_between_samples")->as_bool() &&
                       !memory.find("synchronizes_device")->as_bool() &&
                       memory.find("sampling_errors")->items().empty(),
                   "the footprint, its peak reset at each sample");
    const auto& samples = memory.find("samples")->items();
    KINOMTL_EXPECT(samples.front().find("footprint_bytes") != nullptr &&
                       samples.front().find("footprint_bytes")->as_integer() > 0 &&
                       samples.front().find("active_bytes") == nullptr &&
                       samples.front().find("cache_bytes") == nullptr,
                   "a native memory sample measures process footprint, not an allocator cache");
    KINOMTL_EXPECT(samples.size() == 10 &&
                       samples.back().find("event")->as_string() == "checkpoint" &&
                       samples.back().find("label")->as_string() == "done",
                   "a sample at each start and end and at the checkpoint, none at a restart");
    const auto& around = samples[1].find("active_phases")->items();
    KINOMTL_EXPECT(samples[1].find("event")->as_string() == "phase_start" && around.size() == 1 &&
                       around[0].as_string() == "outer",
                   "a starting phase's sample lists the phases around it, not itself");
    const auto& peaks = memory.find("phase_peaks")->items();
    const auto peak = [&](std::size_t i) {
        return static_cast<std::uint64_t>(peaks[i].find("peak_bytes")->as_integer());
    };
    KINOMTL_EXPECT(peak(2) >= peak(3) + big / 2,
                   "the phase that held 256 MiB peaks above the one after it: " +
                       std::to_string(peak(2)) + " and " + std::to_string(peak(3)));
    KINOMTL_EXPECT(peak(0) >= peak(2), "the outer phase's peak covers its inner phases'");
    const auto observed =
        static_cast<std::uint64_t>(memory.find("observed_run_peak_bytes")->as_integer());
    KINOMTL_EXPECT(observed >= peak(2), "the run's peak is the largest seen");
}

void check_record(const fs::path& dir) {
    const fs::path path = dir / "a_run.json";
    std::ofstream(path) << "an earlier run's log";
    config::RunTimings timings;
    std::vector<config::SidecarFailure> errors;
    {
        config::RunRecord record(path, nullptr, start_payload(), timings, errors);
        const text::JsonValue started = read_json(path);
        const text::JsonValue* bytes = started.find("path_bytes")->find("$bytes");
        KINOMTL_EXPECT(bytes != nullptr && bytes->string() == "61ff" &&
                           started.find("literal_escape")->string() == "a\\xff",
                       "raw bytes use an explicit tag, distinct from a literal backslash escape");
        KINOMTL_EXPECT(
            started.find("status")->string() == "started" && started.find("format") != nullptr &&
                started.find("format")->string() == "kinomtl.run.v4" &&
                started.find("model")->string() == "ltx2" &&
                started.find("started_at") != nullptr && started.find("updated_at") != nullptr &&
                started.find("finished_at") == nullptr &&
                started.find("timings")->find("phases") != nullptr &&
                started.find("sidecar_errors")->array().empty(),
            "the started record, over an earlier file");
        KINOMTL_EXPECT(beside(path).empty(), "nothing beside it before an aborted record");
        text::Value outputs;
        outputs.set("run_log", text::Value::from_string(path.string()));
        text::Value fields;
        fields.set("outputs", outputs);
        record.stage_aborted(fields);
        record.stage_aborted(fields);
        const std::vector<fs::path> staged_files = beside(path);
        const std::string prefix = path.filename().string() + ".aborted-";
        KINOMTL_EXPECT(staged_files.size() == 1 &&
                           staged_files[0].filename().string().starts_with(prefix) &&
                           staged_files[0].filename().string().size() == prefix.size() + 16,
                       "one aborted record staged beside it, in sight, however often it is");
        const fs::path staged = staged_files.empty() ? path : staged_files[0];
        KINOMTL_EXPECT(status_of(staged) == "aborted" && status_of(path) == "started",
                       "the aborted record staged, the log itself still started");
        KINOMTL_EXPECT(read_json(staged).find("finished_at") != nullptr,
                       "an aborted record names when it was staged");
        errors.push_back({"console_log", dir / "a_console.log", "Error: no room"});
        fs::permissions(path, fs::perms(0640));
        fields.set("error", text::Value::from_string("Error: it failed"));
        record.finish("failed", fields);
        const text::JsonValue failed = read_json(path);
        KINOMTL_EXPECT(failed.find("status")->string() == "failed" &&
                           failed.find("error")->string() == "Error: it failed" &&
                           failed.find("finished_at") != nullptr &&
                           failed.find("outputs")->find("run_log") != nullptr &&
                           failed.find("sidecar_errors")->array().size() == 1 &&
                           failed.find("sidecar_errors")->array()[0].find("artifact")->string() ==
                               "console_log",
                       "the failed record with its fields and the sidecar errors since");
        KINOMTL_EXPECT((fs::status(path).permissions() & fs::perms::all) == fs::perms(0640),
                       "the file's mode kept");
    }
    KINOMTL_EXPECT(beside(path).empty(), "the staged record gone with the record");

    const fs::path locked = dir / "locked";
    fs::create_directory(locked);
    fs::permissions(locked, fs::perms::owner_read | fs::perms::owner_exec);
    bool refused = false;
    try {
        config::RunRecord record(locked / "b_run.json", nullptr, start_payload(), timings, errors);
    } catch (const Error& error) {
        refused = std::string(error.what()).starts_with("cannot write run log ");
    }
    fs::permissions(locked, fs::perms::owner_all);
    KINOMTL_EXPECT(refused, "a directory it cannot write refuses the record");
}

void check_stored_values() {
    std::string bytes;
    for (unsigned i = 0; i < 256; ++i) {
        bytes += static_cast<char>(i);
    }
    Value original;
    original.set("paths",
                 Value::make_array({Value::from_string(bytes), Value::from_string("literal\\xff"),
                                    Value::from_string("\xc3\xa9")}));
    const Value encoded = config::encode_stored_values(original);
    const std::string json = text::dump_json(encoded, text::JsonLayout::compact);
    const Value parsed = text::from_json(text::parse_json(std::as_bytes(std::span(json))));
    KINOMTL_EXPECT(config::decode_stored_values(parsed) == original,
                   "all 256 byte values survive standard JSON without confusing literal escapes");
    KINOMTL_EXPECT(encoded.find("paths")->items()[0].find("$bytes")->as_string().size() == 512 &&
                       encoded.find("paths")->items()[2].as_string() == "\xc3\xa9",
                   "only byte strings need tags; Unicode stays readable");
    for (const char* invalid : {R"({"$bytes":"f"})", R"({"$bytes":"gg"})", R"({"$bytes":7})",
                                R"({"$bytes":"ff","extra":1})"}) {
        bool refused = false;
        try {
            (void)config::decode_stored_values(text::from_json(
                text::parse_json(std::as_bytes(std::span(std::string_view(invalid))))));
        } catch (const Error&) {
            refused = true;
        }
        KINOMTL_EXPECT(refused, std::string("malformed byte tag refused: ") + invalid);
    }
    bool refused = false;
    try {
        (void)config::encode_stored_values(encoded);
    } catch (const Error&) {
        refused = true;
    }
    KINOMTL_EXPECT(refused, "an ordinary table cannot impersonate a byte string");
}

}  // namespace

int main() {
    return test::run("run_record", [] {
        test::TemporaryDirectory dir;
        check_text();
        check_timings();
        check_record(dir.path);
        check_stored_values();
    });
}
