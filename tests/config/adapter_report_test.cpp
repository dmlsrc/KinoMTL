// An adapter's run-log record (adapter_report.hpp): its include and exclude terms as given, and the
// targets its terms keep per block, keyed by block number in block order rather than text order;
// with a sigma window, its strength at each of the stage's steps.
#include "config/ltx2/adapter_report.hpp"

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

std::vector<std::string> strings(const text::Value& report, std::string_view key) {
    std::vector<std::string> out;
    if (const text::Value* list = report.find(key)) {
        for (const text::Value& item : list->items()) {
            out.push_back(item.as_string());
        }
    }
    return out;
}

void terms_and_blocks() {
    ltx2::AdapterReceipt receipt;
    receipt.stage = 1;
    receipt.path = "a.safetensors";
    receipt.include = {"attn1@0-15", "ff"};
    receipt.exclude = {"gate.attn1"};
    receipt.target_blocks = {{2, 6}, {10, 4}};
    const text::Value report = config::ltx2::adapter_report(receipt);
    KINOMTL_EXPECT(strings(report, "include") == receipt.include &&
                       strings(report, "exclude") == receipt.exclude,
                   "the include and exclude terms are recorded as given");
    const text::Value* blocks = report.find("target_blocks");
    KINOMTL_EXPECT(
        blocks != nullptr && blocks->members().size() == 2 && blocks->members()[0].first == "2" &&
            blocks->members()[0].second.as_integer() == 6 && blocks->members()[1].first == "10" &&
            blocks->members()[1].second.as_integer() == 4,
        "the kept targets are counted per block in block order");
}

void step_strengths() {
    ltx2::AdapterReceipt receipt;
    receipt.stage = 1;
    receipt.path = "sol.safetensors";
    KINOMTL_EXPECT(config::ltx2::adapter_report(receipt).find("step_strengths") == nullptr,
                   "an entry without a window records no step strengths");
    receipt.step_strengths = {0.0, 0.0, 1.0, 0.5};
    const text::Value report = config::ltx2::adapter_report(receipt);
    std::vector<double> recorded;
    if (const text::Value* steps = report.find("step_strengths")) {
        for (const text::Value& step : steps->items()) {
            recorded.push_back(step.as_real());
        }
    }
    KINOMTL_EXPECT(recorded == receipt.step_strengths,
                   "a windowed entry records its strength at each step of the stage");
}

void evaluated_schedule() {
    const std::array draft = {1.0f, 0.975f, 0.909375f, 0.725f, 0.0f};
    const std::array refine = {0.909375f, 0.725f, 0.421875f, 0.0f};
    ltx2::AdapterSelection entry;
    entry.strength = 0.8;
    entry.sigma_window =
        ltx2::parse_sigma_window("0.975:0.909375@0.5,1:0", ltx2::BandValue::strength);
    entry.stage2_strength = 0.0;
    entry.stage2_steps = {1};
    KINOMTL_EXPECT(
        config::ltx2::adapter_schedule_text(entry, draft, refine) ==
            "stage 1 at 0.8 in window 0.975:0.909375@0.5,1:0, step strengths [0.8, 0.5, 0.5, "
            "0.8], stage 2 at 0, step strengths [0, 0, 0]",
        "the first matching band includes both FP32 bounds, a band without a strength uses the "
        "base strength, and an off stage's authored list has no effect");
    KINOMTL_EXPECT(config::ltx2::adapter_schedule_text(entry, {}, refine) ==
                       "stage 2 at 0, step strengths [0, 0, 0]",
                   "a skipped stage supplies no evaluated strengths");
}

}  // namespace

int main() {
    return test::run("adapter_report", [] {
        terms_and_blocks();
        step_strengths();
        evaluated_schedule();
    });
}
