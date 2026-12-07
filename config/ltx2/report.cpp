#include "config/ltx2/report.hpp"

#include <string>

#include "kinomtl/ltx2/prompt_weights.hpp"

namespace kinomtl::config::ltx2 {

text::Value prompt_report(const kinomtl::ltx2::PromptReport& report) {
    text::Value out;
    out.set("tokens", text::Value::from_integer(report.tokens));
    out.set("tokenize_seconds", text::Value::from_real(report.tokenize_seconds));
    out.set("gemma_seconds", text::Value::from_real(report.gemma.seconds));
    out.set("gemma_read_seconds", text::Value::from_real(report.gemma.read_seconds));
    out.set("gemma_wait_seconds", text::Value::from_real(report.gemma.wait_seconds));
    out.set("gemma_bind_seconds", text::Value::from_real(report.gemma.bind_seconds));
    out.set("encoder_bind_seconds", text::Value::from_real(report.encoder.bind_seconds));
    out.set("encoder_seconds", text::Value::from_real(report.encoder.encode_seconds));
    out.set("encoder_weight_bytes", text::Value::from_integer(report.encoder.weight_bytes));
    out.set("prompt_seconds", text::Value::from_real(report.seconds));
    // Its weighted phrases, each with the context rows its tokens fill.
    if (!report.weights.empty()) {
        text::Value list = text::Value::make_array({});
        for (const kinomtl::ltx2::PromptWeightReport& weight : report.weights) {
            text::Value record;
            record.set("phrase", text::Value::from_string(weight.phrase));
            record.set("weight", text::Value::from_real(weight.weight));
            record.set("streams", text::Value::from_string(std::string(
                                      kinomtl::ltx2::weighted_streams_name(weight.streams))));
            record.set("first_row", text::Value::from_integer(weight.first_row));
            record.set("end_row", text::Value::from_integer(weight.end_row));
            list.items().push_back(std::move(record));
        }
        out.set("weights", std::move(list));
    }
    return out;
}

text::Value duration_report(const kinomtl::ltx2::DurationReport& report) {
    text::Value out;
    out.set("head", text::Value::from_string(report.head));
    out.set("log_seconds", text::Value::from_real(report.log_seconds));
    out.set("seconds", text::Value::from_real(report.seconds));
    out.set("min_seconds", text::Value::from_real(report.min_seconds));
    out.set("max_seconds", text::Value::from_real(report.max_seconds));
    out.set("frames", text::Value::from_integer(report.frames));
    out.set("clamped", text::Value::from_bool(report.clamped));
    out.set("outside_bounds", text::Value::from_bool(report.outside));
    out.set("run_seconds", text::Value::from_real(report.run_seconds));
    return out;
}

}  // namespace kinomtl::config::ltx2
