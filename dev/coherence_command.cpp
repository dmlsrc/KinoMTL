// `kinomtl-dev coherence`: a run's temporal coherence gains, from its run log.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <format>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "dev/commands.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/print.hpp"
#include "kinomtl/whole_file.hpp"

namespace kinomtl::dev {

namespace {

constexpr std::string_view kArguments = "RUN_LOG";
constexpr std::string_view kAbout =
    "Prints the temporal coherence of the run RUN_LOG records, a run's STEM_run.json: for each "
    "stage and step that took it, numbered in its stage's schedule and named by its chunk and "
    "attempt where the stage ran several (chunks, or the AdaIN guard's retry), its tau and the "
    "least, median and largest gain over the transformer's blocks, and with --blocks each "
    "block's cross-frame intensity and gain.";

std::vector<cli::Option> options(CoherenceArguments& a) {
    return {cli::flag("--blocks", "each block's cross-frame intensity and gain, a line each",
                      a.blocks)};
}

std::string help() {
    CoherenceArguments scratch;
    return cli::command_help("kinomtl-dev", "coherence", kArguments, kAbout, options(scratch));
}

int run(std::span<const std::string_view> arguments, Leftovers*) {
    const CoherenceArguments request = read_coherence(arguments);
    const std::expected<std::string, std::error_code> bytes = read_whole_file(request.run_log);
    if (!bytes) {
        throw Error("coherence: cannot read " + request.run_log.string() + ": " +
                    bytes.error().message());
    }
    const text::JsonValue payload = text::parse_json(std::as_bytes(std::span(*bytes)));
    kinomtl::text::print(stdout, "{}", coherence_listing(payload, request.blocks).c_str());
    return 0;
}

// A number of an object's member, or nothing.
const text::JsonValue* number(const text::JsonValue& object, std::string_view name) {
    const text::JsonValue* value = object.find(name);
    return value != nullptr && (value->is(text::JsonValue::Kind::real) ||
                                value->is(text::JsonValue::Kind::integer))
               ? value
               : nullptr;
}

// A step record's chunk or attempt, 0 for a run log that records none.
std::int64_t place(const text::JsonValue& coherence, std::string_view name) {
    const text::JsonValue* value = coherence.find(name);
    return value != nullptr && value->is(text::JsonValue::Kind::integer) ? value->integer() : 0;
}

}  // namespace

CoherenceArguments read_coherence(std::span<const std::string_view> arguments) {
    CoherenceArguments request;
    const std::vector<std::string_view> positionals =
        cli::parse("coherence", arguments, options(request));
    cli::expect_positionals("coherence", positionals, {"RUN_LOG"});
    request.run_log = std::string(positionals[0]);
    return request;
}

std::string coherence_listing(const text::JsonValue& payload, bool blocks) {
    const text::JsonValue* report = payload.find("report");
    if (report == nullptr || !report->is(text::JsonValue::Kind::object)) {
        throw Error("coherence: the run log holds no report; a run that completed writes one");
    }
    std::string out;
    for (const int stage : {1, 2}) {
        const text::JsonValue* steps = report->find(stage == 1 ? "stage1_steps" : "stage2_steps");
        if (steps == nullptr || !steps->is(text::JsonValue::Kind::array)) {
            continue;
        }
        const std::vector<text::JsonValue>& list = steps->array();
        // The chunks and attempts the listed steps ran in, in order. Each runs the stage's whole
        // schedule, so they part its steps into runs of one length, a step's place in its run
        // its place in the schedule.
        std::vector<std::pair<std::int64_t, std::int64_t>> runs;
        std::set<std::int64_t> chunks, attempts;
        for (const text::JsonValue& step : list) {
            const text::JsonValue* coherence = step.find("coherence");
            if (coherence != nullptr && coherence->is(text::JsonValue::Kind::object)) {
                const std::pair run{place(*coherence, "chunk"), place(*coherence, "attempt")};
                if (!std::ranges::contains(runs, run)) {
                    runs.push_back(run);
                }
                chunks.insert(run.first);
                attempts.insert(run.second);
            }
        }
        if (runs.empty()) {
            continue;
        }
        if (list.size() % runs.size() != 0) {
            throw Error(std::format(
                "coherence: stage {}'s {} steps do not part evenly among the {} chunks and "
                "attempts its steps name",
                stage, list.size(), runs.size()));
        }
        const std::size_t count = list.size() / runs.size();
        for (std::size_t index = 0; index < list.size(); ++index) {
            const text::JsonValue* coherence = list[index].find("coherence");
            if (coherence == nullptr || !coherence->is(text::JsonValue::Kind::object)) {
                continue;
            }
            // The step, in its chunk and attempt where the stage ran several.
            std::string step = std::format("stage {}", stage);
            if (chunks.size() > 1) {
                step += std::format(" chunk {}", place(*coherence, "chunk") + 1);
            }
            if (attempts.size() > 1) {
                step += std::format(" attempt {}", place(*coherence, "attempt") + 1);
            }
            step += std::format(" step {}", index % count + 1);
            const text::JsonValue* tau = number(*coherence, "tau");
            const text::JsonValue* least = number(*coherence, "gain_min");
            const text::JsonValue* median = number(*coherence, "gain_median");
            const text::JsonValue* largest = number(*coherence, "gain_max");
            if (tau == nullptr || least == nullptr || median == nullptr || largest == nullptr) {
                throw Error("coherence: " + step + "'s record lacks its tau or its gains' spread");
            }
            out += std::format("{}/{}: tau {:g}, gain {:.6f} to {:.6f}, median {:.6f}\n", step,
                               count, tau->real(), least->real(), largest->real(), median->real());
            if (!blocks) {
                continue;
            }
            const text::JsonValue* cfi = coherence->find("cfi");
            const text::JsonValue* gains = coherence->find("gains");
            if (cfi == nullptr || gains == nullptr || !cfi->is(text::JsonValue::Kind::array) ||
                !gains->is(text::JsonValue::Kind::array) ||
                cfi->array().size() != gains->array().size()) {
                throw Error("coherence: " + step +
                            "'s record lacks a CFI and a gain for each block");
            }
            for (std::size_t block = 0; block < gains->array().size(); ++block) {
                out += std::format("  block {}: CFI {:.6f}, gain {:.6f}\n", block,
                                   cfi->array()[block].real(), gains->array()[block].real());
            }
        }
    }
    return out.empty() ? std::string("no step took temporal coherence\n") : out;
}

extern const Command kCoherence{
    .name = "coherence",
    .summary = "a run's temporal coherence gains, from its run log",
    .help = help,
    .run = run,
};

}  // namespace kinomtl::dev
