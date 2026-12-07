#include "config/run_record.hpp"

#include <cxxabi.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string_view>
#include <system_error>
#include <typeinfo>
#include <utility>

#include "config/footprint.hpp"
#include "config/serialization.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/write.hpp"

namespace kinomtl::config {

namespace {

using text::Value;

}  // namespace

std::string utc_timestamp() {
    return std::format("{:%FT%TZ}", std::chrono::floor<std::chrono::microseconds>(
                                        std::chrono::system_clock::now()));
}

std::string failure_text(const std::exception& error) {
    const char* mangled = typeid(error).name();
    int status = 0;
    const std::unique_ptr<char, decltype(&std::free)> demangled(
        abi::__cxa_demangle(mangled, nullptr, nullptr, &status), &std::free);
    std::string type = status == 0 && demangled ? demangled.get() : mangled;
    if (const std::size_t colon = type.rfind("::"); colon != std::string::npos) {
        type = type.substr(colon + 2);
    }
    return type + ": " + error.what();
}

// ---------------------------------------------------------------------------------------------
// RunTimings

RunTimings::RunTimings() : started_(Clock::now()) {
    try {
        reset_footprint_interval();
    } catch (const Error&) {
        // The first sample then reports the peak since the process started.
    }
}

double RunTimings::now() const {
    return std::chrono::duration<double>(Clock::now() - started_).count();
}

std::optional<std::uint64_t> RunTimings::sample(std::string_view event,
                                                std::optional<std::string> phase,
                                                std::optional<std::string> label) {
    // What a sample and a sampling error both record: when, at which event, in which phase.
    text::Value identity;
    identity.set("elapsed_seconds", text::Value::from_real(now()));
    identity.set("event", text::Value::from_string(event));
    identity.set("phase", text::Value::string_or_null(phase));
    identity.set("label", text::Value::string_or_null(label));
    try {
        const FootprintSample counters = sample_footprint();
        text::Value record = identity;
        text::Value running = text::Value::make_array();
        for (const std::size_t index : stack_) {
            running.items().push_back(text::Value::from_string(phases_[index].name));
        }
        record.set("active_phases", std::move(running));
        record.set("footprint_bytes", text::Value::from_integer(counters.current));
        record.set("peak_bytes_since_previous_sample",
                   text::Value::from_integer(counters.peak_since_previous));
        samples_.push_back(std::move(record));
        const std::uint64_t interval = std::max(counters.current, counters.peak_since_previous);
        observed_peak_ = std::max(observed_peak_, interval);
        for (const std::size_t index : stack_) {
            phases_[index].peak = std::max(phases_[index].peak, interval);
        }
        return counters.current;
    } catch (const Error& error) {
        text::Value record = std::move(identity);
        record.set("error", text::Value::from_string(failure_text(error)));
        errors_.push_back(std::move(record));
        return std::nullopt;
    }
}

void RunTimings::start(std::string_view phase, std::optional<std::int64_t> total,
                       std::string_view unit) {
    const double at = now();
    if (const auto running = active_.find(phase); running != active_.end()) {
        phases_[running->second].ended = at;
        std::erase(stack_, running->second);
        active_.erase(running);
    }
    Phase timing;
    timing.name = std::string(phase);
    if (!stack_.empty()) {
        timing.parent = phases_[stack_.back()].name;
    }
    timing.depth = static_cast<std::int64_t>(stack_.size());
    timing.total = total;
    timing.unit = std::string(unit);
    timing.started = at;
    phases_.push_back(std::move(timing));
    const std::size_t index = phases_.size() - 1;
    // Only what is live at its start counts toward a phase's peak, not the interval before it.
    if (const std::optional<std::uint64_t> live = sample("phase_start", std::string(phase), {})) {
        phases_[index].peak = *live;
    }
    active_[std::string(phase)] = index;
    stack_.push_back(index);
    if (on_change) {
        on_change();
    }
}

void RunTimings::advance(std::string_view phase, double units) {
    const auto running = active_.find(phase);
    if (running == active_.end()) {
        return;
    }
    Phase& timing = phases_[running->second];
    timing.completed += units;
    if (units > 0) {
        const double at = now();
        text::Value record;
        record.set("advance", text::Value::from_real(units));
        record.set("completed", text::Value::from_real(timing.completed));
        record.set("duration_seconds",
                   text::Value::from_real(at - timing.last_advance.value_or(timing.started)));
        timing.advances.push_back(std::move(record));
        timing.last_advance = at;
    }
    if (on_change) {
        on_change();
    }
}

void RunTimings::end(std::string_view phase) {
    const auto running = active_.find(phase);
    std::optional<std::size_t> index;
    if (running != active_.end()) {
        index = running->second;
        phases_[*index].ended = now();
        active_.erase(running);
    }
    sample("phase_end", std::string(phase), {});
    if (index) {
        std::erase(stack_, *index);
    }
    if (on_change) {
        on_change();
    }
}

void RunTimings::checkpoint(std::string_view label) {
    sample("checkpoint", {}, std::string(label));
}

text::Value RunTimings::timings() const {
    const double at = now();
    text::Value phases = text::Value::make_array();
    for (const Phase& timing : phases_) {
        text::Value record;
        record.set("phase", text::Value::from_string(timing.name));
        record.set("parent_phase", text::Value::string_or_null(timing.parent));
        record.set("depth", text::Value::from_integer(timing.depth));
        record.set("total", timing.total ? text::Value::from_integer(*timing.total)
                                         : text::Value::make_null());
        record.set("unit", text::Value::from_string(timing.unit));
        record.set("completed", text::Value::from_real(timing.completed));
        record.set("started_seconds", text::Value::from_real(timing.started));
        record.set("duration_seconds",
                   text::Value::from_real(timing.ended.value_or(at) - timing.started));
        record.set("status", text::Value::from_string(timing.ended ? "completed" : "active"));
        if (!timing.advances.empty()) {
            record.set("advances", text::Value::make_array(timing.advances));
        }
        phases.items().push_back(std::move(record));
    }
    text::Value out;
    out.set("total_seconds", text::Value::from_real(at));
    out.set("phases", std::move(phases));
    return out;
}

text::Value RunTimings::memory() const {
    text::Value peaks = text::Value::make_array();
    for (const Phase& timing : phases_) {
        text::Value record;
        record.set("phase", text::Value::from_string(timing.name));
        record.set("parent_phase", text::Value::string_or_null(timing.parent));
        record.set("depth", text::Value::from_integer(timing.depth));
        record.set("peak_bytes", text::Value::from_integer(timing.peak));
        peaks.items().push_back(std::move(record));
    }
    text::Value out;
    out.set("counter_source", text::Value::from_string("process_footprint"));
    out.set("unit", text::Value::from_string("bytes"));
    out.set("synchronizes_device", text::Value::from_bool(false));
    out.set("peak_reset_between_samples", text::Value::from_bool(true));
    out.set("observed_run_peak_bytes", text::Value::from_integer(observed_peak_));
    out.set("phase_peaks", std::move(peaks));
    out.set("samples", text::Value::make_array(samples_));
    out.set("sampling_errors", text::Value::make_array(errors_));
    return out;
}

// ---------------------------------------------------------------------------------------------
// RunRecord

RunRecord::RunRecord(std::filesystem::path path, Leftovers* leftovers, text::Value start,
                     const RunTimings& timings, const std::vector<SidecarFailure>& errors)
    : path_(std::move(path)), payload_(std::move(start)), timings_(timings), errors_(errors) {
    const std::filesystem::path parent = path_.has_parent_path() ? path_.parent_path() : ".";
    std::error_code ignored;
    std::filesystem::create_directories(parent, ignored);
    // Two names beside the log that nothing has; replace() makes the partial exclusively each
    // time, so nothing else there is ever written over.
    for (int attempt = 0; attempt < 8 && staged_.empty(); ++attempt) {
        const std::string suffix = std::format("{:08x}{:08x}", arc4random(), arc4random());
        const std::filesystem::path staged =
            parent / (path_.filename().string() + ".aborted-" + suffix);
        const std::filesystem::path scratch =
            parent / (path_.filename().string() + ".partial-" + suffix);
        if (!std::filesystem::exists(std::filesystem::symlink_status(staged, ignored)) &&
            !std::filesystem::exists(std::filesystem::symlink_status(scratch, ignored))) {
            staged_ = staged;
            scratch_ = scratch;
        }
    }
    if (staged_.empty()) {
        throw Error("cannot write run log " + path_.string() + ": no unused names beside it");
    }
    scratch_leftover_ = Leftover(leftovers, scratch_, Leftovers::Kind::file);
    staged_leftover_ = Leftover(leftovers, staged_, Leftovers::Kind::file);
    move_ = Leftover(leftovers, staged_, path_);
    payload_.set("format", text::Value::from_string(kRunFormat));
    payload_.set("status", text::Value::from_string("started"));
    payload_.set("started_at", text::Value::from_string(utc_timestamp()));
    replace(path_, text("started", text::Value()));
}

RunRecord::~RunRecord() {
    move_ = Leftover();
    std::error_code ignored;
    std::filesystem::remove(staged_, ignored);
    std::filesystem::remove(scratch_, ignored);
}

std::string RunRecord::text(std::string_view status, const text::Value& fields) const {
    text::Value payload = payload_;
    const std::string now = utc_timestamp();
    payload.set("status", text::Value::from_string(status));
    payload.set("updated_at", text::Value::from_string(now));
    payload.set("timings", timings_.timings());
    payload.set("memory", timings_.memory());
    text::Value errors = text::Value::make_array();
    for (const SidecarFailure& failure : errors_) {
        text::Value record;
        record.set("artifact", text::Value::from_string(failure.artifact));
        record.set("path", text::Value::from_string(failure.path.string()));
        record.set("error", text::Value::from_string(failure.error));
        errors.items().push_back(std::move(record));
    }
    payload.set("sidecar_errors", std::move(errors));
    if (status != "started") {
        payload.set("finished_at", text::Value::from_string(now));
    }
    for (const auto& [key, value] : fields.members()) {
        payload.set(key, value);
    }
    return text::dump_json(encode_stored_values(std::move(payload)), text::JsonLayout::indented) +
           "\n";
}

void RunRecord::replace(const std::filesystem::path& target, const std::string& text) const {
    const auto fail = [&](std::string_view what) {
        throw Error("cannot write run log " + path_.string() + ": " + std::string(what) + ": " +
                    std::strerror(errno));
    };
    // A file there keeps its mode; a new one takes 0666 less the umask.
    struct stat existing{};
    const bool replacing = ::lstat(target.c_str(), &existing) == 0 && S_ISREG(existing.st_mode);
    const int fd = ::open(scratch_.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0666);
    if (fd < 0) {
        fail("its partial file cannot be made");
    }
    // The partial is made anew each time, so one left by a failure would stop every later record.
    const auto abandon = [&](int open_fd, std::string_view what) {
        const int error = errno;
        if (open_fd >= 0) {
            ::close(open_fd);
        }
        ::unlink(scratch_.c_str());
        errno = error;
        fail(what);
    };
    std::size_t done = 0;
    while (done < text.size()) {
        const auto remaining = std::string_view(text).substr(done);
        const ssize_t wrote = ::write(fd, remaining.data(), remaining.size());
        if (wrote < 0 && errno == EINTR) {
            continue;
        }
        if (wrote <= 0) {
            abandon(fd, "writing it failed");
        }
        done += static_cast<std::size_t>(wrote);
    }
    if (replacing && ::fchmod(fd, existing.st_mode & 07777) != 0) {
        abandon(fd, "its mode cannot be kept");
    }
    if (::close(fd) != 0) {
        abandon(-1, "writing it failed");
    }
    if (::rename(scratch_.c_str(), target.c_str()) != 0) {
        abandon(-1, "moving it into place failed");
    }
}

void RunRecord::stage_aborted(const text::Value& fields) {
    replace(staged_, text("aborted", fields));
}

void RunRecord::finish(std::string_view status, const text::Value& fields) {
    move_ = Leftover();
    for (const auto& [key, value] : fields.members()) {
        payload_.set(key, value);
    }
    replace(path_, text(status, text::Value()));
}

}  // namespace kinomtl::config
