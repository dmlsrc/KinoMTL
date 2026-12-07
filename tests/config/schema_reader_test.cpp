// A model's options read from KinoMTL's declarations (schema_reader.hpp): the shared options and
// the model's own in its layout's order; each option's flags and variable spelled from its name, a
// boolean's --no- spelling, a record's item and member flags and a negatable member's --no-
// spelling, each member flag's value name and help in the members' order (for a record not run,
// those it gives), a variable named otherwise or none;
// how KinoMTL takes it, a fixed option with its value and reason; its restart policies, a shared
// option's at every stage; the layout's groups and the implications. Each refusal names the file
// and the option: a key unknown or missing, a value of another kind, a name that is no type, takes
// or stage mode, a name not of lowercase letters, digits and underscores, a name twice, a model's
// option with a shared option's name, a shared name that begins with the model's, a policy for a
// stage the model lacks, a shared option with a model's stages, an option the layout leaves out or
// lists twice, an implication of an undeclared option, a negatable name or a described member flag
// that is no member a flag sets, a member flag described twice, a fixed option without its reason,
// a running one without its help, a running record's member flag without its value name and help,
// a running one without a default and without the starter's value
// or example, a starter's value or example for an option not run, a record on an option that holds
// none, a fraction for an option that is no number, a document that is not JSON. And LTX-2's own
// files read.
#include "config/schema_reader.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/field.hpp"
#include "config/ltx2/schema_files.hpp"
#include "kinomtl/text/value.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

// Declarations a test builds, kept alive while it reads them.
struct Documents {
    std::string shared = R"({"options": [
        {"name": "out", "type": "path", "takes": "runs", "default": null, "metavar": "PATH",
         "help": "the output", "example": "\"o.mp4\""},
        {"name": "quiet", "type": "boolean", "takes": "runs", "default": "false", "metavar": "",
         "help": "say nothing", "locked_at_restart": "a restart speaks"},
        {"name": "home", "type": "path", "takes": "runs", "default": "\"~/h\"", "metavar": "DIR",
         "help": "the home", "variable": "HOME_DIR", "expand_home": true}]})";
    std::string own = R"({"model": "m", "stages": ["s1", "s2"],
        "layout": [{"group": "Run", "help": "the run", "options": ["size", "out", "pics"]},
                   {"group": "Other", "options": ["rate", "quiet", "home", "mode"]}],
        "implications": [{"trigger": "quiet", "value": true,
                          "implies": [{"name": "size", "value": 2}]}],
        "options": [
        {"name": "size", "type": "integer", "takes": "runs", "default": "4", "minimum": 1,
         "maximum": 8.5, "exclusive_minimum": true, "metavar": "N", "help": "the size",
         "starter": "2",
         "restart": {"s2": {"mode": "locked", "reason": "fixed by the run"},
                     "s1": {"mode": "ignored", "reason": "s1 reads none"}}},
        {"name": "rate", "type": "number", "takes": "planned", "default": "1.5", "fraction": true},
        {"name": "mode", "type": "choice", "takes": "one value", "default": "\"a\"",
         "choices": ["a", "b"], "value": "\"a\"", "reason": "one mode"},
        {"name": "pics", "type": "images", "takes": "runs", "default": "[]", "metavar": "PATH",
         "help": "the pictures",
         "record": {"item": "pic", "members": ["path", "frame_index", "strength"],
                    "member_flags": {"strength": {"metavar": "S", "help": "the strength"},
                                     "frame_index": {"metavar": "POS", "help": "the frame"}},
                    "required": ["path"]}}]})";
};

config::ModelSchema read(const Documents& d) {
    return config::read_schema(
        {"M", std::as_bytes(std::span(d.own)), std::as_bytes(std::span(d.shared))});
}

// What reading `d` throws, or "none".
std::string refusal(const Documents& d) {
    return test::thrown([&] { read(d); });
}

// `d` with `from` replaced by `to` in its `which` document, which must hold it.
Documents with(Documents d, std::string Documents::* which, std::string_view from,
               std::string_view to) {
    std::string& text = d.*which;
    const std::size_t at = text.find(from);
    if (at == std::string::npos) {
        throw std::runtime_error("the test document lacks " + std::string(from));
    }
    text.replace(at, from.size(), to);
    return d;
}

void check_read() {
    const config::ModelSchema schema = read(Documents{});
    KINOMTL_EXPECT(schema.model == "m" && schema.stages == std::vector<std::string>({"s1", "s2"}),
                   "the model and its stages");
    std::vector<std::string> order;
    for (const config::GenerateField& f : schema.fields) {
        order.push_back(f.path);
    }
    KINOMTL_EXPECT(
        order == std::vector<std::string>({"size", "out", "pics", "rate", "quiet", "home", "mode"}),
        "the options in the layout's order, shared and own alike");
    const config::GenerateField& size = schema.fields[0];
    KINOMTL_EXPECT(size.flags == std::vector<std::string>({"--size"}) && size.false_flags.empty() &&
                       size.action == config::FieldAction::store &&
                       size.variable == "KINOMTL_M_SIZE" && size.default_toml == "4" &&
                       size.minimum == 1.0 && size.maximum == 8.5 && size.exclusive_minimum &&
                       size.support == config::FieldSupport::runs && size.metavar == "N" &&
                       size.help == "the size" && !size.shared && size.starter == "2" &&
                       size.example.empty(),
                   "a model's option, its flag and variable spelled from its name, and the value "
                   "the starter sets");
    KINOMTL_EXPECT(size.at_restart("s2").mode == config::StageMode::locked &&
                       size.at_restart("s2").reason == "fixed by the run" &&
                       size.at_restart("s1").mode == config::StageMode::ignored &&
                       size.at_restart("s3").mode == config::StageMode::open,
                   "its restart policies by stage, open where none is given");
    const config::GenerateField& out = schema.fields[1];
    KINOMTL_EXPECT(out.shared && out.variable == "KINOMTL_OUT" && out.flags.front() == "--out" &&
                       out.at_restart("s2").mode == config::StageMode::open &&
                       out.example == "\"o.mp4\"",
                   "a shared option's variable without the model's name; the starter's example "
                   "for an option without a default");
    const config::GenerateField& pics = schema.fields[2];
    KINOMTL_EXPECT(pics.action == config::FieldAction::record && pics.record_item == "pic" &&
                       pics.flags == std::vector<std::string>(
                                         {"--pic", "--pic-frame-index", "--pic-strength"}) &&
                       pics.record_required == std::vector<std::string>({"path"}),
                   "a record's item flag and a flag per member but its path");
    KINOMTL_EXPECT(pics.member_flags ==
                       std::vector<config::MemberFlag>({{"--pic-frame-index", "POS", "the frame"},
                                                        {"--pic-strength", "S", "the strength"}}),
                   "each member flag with its value's name and help, in the members' order");
    const config::GenerateField planned =
        read(with(with(Documents{}, &Documents::own, R"("type": "images", "takes": "runs")",
                       R"("type": "images", "takes": "planned")"),
                  &Documents::own, R"("strength": {"metavar": "S", "help": "the strength"},)", ""))
            .fields[2];
    KINOMTL_EXPECT(planned.member_flags ==
                       std::vector<config::MemberFlag>({{"--pic-frame-index", "POS", "the frame"}}),
                   "a record not run describes only the member flags it gives");
    const config::GenerateField negated =
        read(with(Documents{}, &Documents::own, R"("required": ["path"]})",
                  R"("required": ["path"], "negatable": ["strength"]})"))
            .fields[2];
    KINOMTL_EXPECT(
        negated.flags == std::vector<std::string>({"--pic", "--pic-frame-index", "--pic-strength",
                                                   "--no-pic-strength"}) &&
            negated.false_flags == std::vector<std::string>({"--no-pic-strength"}),
        "a negatable member's --no- spelling after the member flags");
    const config::GenerateField& rate = schema.fields[3];
    KINOMTL_EXPECT(
        rate.support == config::FieldSupport::planned && rate.fraction && rate.help.empty(),
        "a planned option, without help");
    const config::GenerateField& quiet = schema.fields[4];
    KINOMTL_EXPECT(quiet.action == config::FieldAction::boolean &&
                       quiet.flags == std::vector<std::string>({"--quiet", "--no-quiet"}) &&
                       quiet.false_flags == std::vector<std::string>({"--no-quiet"}) &&
                       quiet.at_restart("s1").mode == config::StageMode::locked &&
                       quiet.at_restart("anything").reason == "a restart speaks",
                   "a boolean's two flags; a shared option locked at every restart");
    const config::GenerateField& home = schema.fields[5];
    KINOMTL_EXPECT(home.variable == "HOME_DIR" && home.expand_home,
                   "a variable named otherwise, a path whose ~ the command line expands");
    const config::GenerateField& mode = schema.fields[6];
    KINOMTL_EXPECT(mode.support == config::FieldSupport::one_value && mode.fixed == "\"a\"" &&
                       mode.reason == "one mode" &&
                       mode.choices == std::vector<std::string>({"a", "b"}),
                   "an option KinoMTL runs at one value, with its reason");
    KINOMTL_EXPECT(schema.groups.size() == 2 && schema.groups[0].title == "Run" &&
                       schema.groups[0].help == "the run" && schema.groups[1].help.empty() &&
                       schema.groups[1].names.size() == 4,
                   "the layout's groups");
    KINOMTL_EXPECT(schema.implications.size() == 1 && schema.implications[0].trigger == "quiet" &&
                       schema.implications[0].implies[0].first == "size" &&
                       schema.implications[0].implies[0].second == text::Value::from_integer(2),
                   "an implication");
}

void check_refusals() {
    using D = Documents;
    const std::pair<Documents, std::string> cases[] = {
        {with(D{}, &D::own, R"("fraction": true)", R"("fraction": true, "color": 1)"),
         "M's options, option 1: unknown key \"color\""},
        {with(D{}, &D::own, R"("takes": "planned", )", ""),
         "M's options, option 1: no key \"takes\""},
        {with(D{}, &D::own, R"("type": "number")", R"("type": "real")"),
         "M's options, option 1, rate, type: \"real\" names nothing here"},
        {with(D{}, &D::own, R"("takes": "planned")", R"("takes": "some")"),
         "M's options, option 1, rate, takes: \"some\" names nothing here"},
        {with(D{}, &D::own, R"("name": "rate")", R"("name": "Rate")"),
         "M's options, option 1: \"Rate\" is no name: a lowercase letter, then lowercase letters, "
         "digits and underscores"},
        {with(D{}, &D::own, R"("name": "rate")", R"("name": "size")"),
         "M's options, size: is declared twice"},
        {with(D{}, &D::own, R"("name": "rate")", R"("name": "out")"),
         "M's options, out: is a shared option's name"},
        {with(D{}, &D::shared, R"("name": "out")", R"("name": "m_out")"),
         "the shared options, m_out: begins with m_, so its variable reads as m's own"},
        {with(D{}, &D::own, R"("s1": {"mode")", R"("s9": {"mode")"),
         "M's options, size: a restart policy for s9, which is no stage of m"},
        {with(D{}, &D::own, R"("mode": "ignored")", R"("mode": "maybe")"),
         "M's options, option 0, size, restart, s1, mode: \"maybe\" names nothing here"},
        {with(D{}, &D::shared, R"("example": "\"o.mp4\""})",
              R"("example": "\"o.mp4\"", "restart": {}})"),
         "the shared options, option 0, out: is shared, so no model's stage names how a restart "
         "takes it"},
        {with(D{}, &D::own, R"("help": "the size",)",
              R"("help": "the size", "locked_at_restart": "x",)"),
         "M's options, option 0, size: is the model's own, so its stages say how a restart takes "
         "it"},
        {with(D{}, &D::own, R"("options": ["size", "out", "pics"])",
              R"("options": ["size", "out"])"),
         "M's options, layout: pics is in no group"},
        {with(D{}, &D::own, R"("options": ["size", "out", "pics"])",
              R"("options": ["size", "out", "pics", "size"])"),
         "M's options, layout, Run: size is listed twice"},
        {with(D{}, &D::own, R"("options": ["size", "out", "pics"])",
              R"("options": ["size", "out", "pics", "gone"])"),
         "M's options, layout, Run: gone is not declared"},
        {with(D{}, &D::own, R"("trigger": "quiet")", R"("trigger": "loud")"),
         "M's options, implications, implication 0, trigger: loud is not declared"},
        {with(D{}, &D::own, R"("required": ["path"]})",
              R"("required": ["path"], "negatable": ["path"]})"),
         "M's options, option 3, pics, record, negatable: \"path\" is no member a flag sets"},
        {with(D{}, &D::own, R"("required": ["path"]})",
              R"("required": ["path"], "negatable": ["color"]})"),
         "M's options, option 3, pics, record, negatable: \"color\" is no member a flag sets"},
        {with(D{}, &D::own, R"("strength": {"metavar")", R"("path": {"metavar")"),
         "M's options, option 3, pics, record, member_flags: \"path\" is no member a flag sets"},
        {with(D{}, &D::own, R"("strength": {"metavar")", R"("color": {"metavar")"),
         "M's options, option 3, pics, record, member_flags: \"color\" is no member a flag sets"},
        {with(D{}, &D::own, R"("frame_index": {"metavar")",
              R"("strength": {"metavar": "S", "help": "again"}, "frame_index": {"metavar")"),
         "M's options, option 3, pics, record, member_flags: key \"strength\" twice"},
        {with(D{}, &D::own, R"("strength": {"metavar": "S", "help": "the strength"},)", ""),
         "M's options, option 3, pics, record, member_flags: runs, so strength needs metavar and "
         "help"},
        {with(D{}, &D::own, R"({"metavar": "S", "help": "the strength"})", R"({"metavar": "S"})"),
         "M's options, option 3, pics, record, member_flags, strength: no key \"help\""},
        {with(D{}, &D::own, R"(, "reason": "one mode")", ""),
         "M's options, option 2, mode: takes one value, so it needs value and reason"},
        {with(D{}, &D::own, R"("metavar": "N", "help": "the size",)", ""),
         "M's options, option 0, size: runs, so it needs metavar and help"},
        {with(D{}, &D::own, R"("takes": "planned", "default": "1.5")",
              R"("takes": "planned", "default": "1.5", "record": {"item": "x", "members": [],
                 "required": []})"),
         "M's options, option 1, rate: holds no records, so it takes no record"},
        {with(D{}, &D::own, R"("type": "number")", R"("type": "integer")"),
         "M's options, option 1, rate: is not a number, so it takes no fraction"},
        {with(D{}, &D::shared, R"("expand_home": true)", R"("expand_home": "yes")"),
         "the shared options, option 2, home, expand_home: not true or false"},
        {with(D{}, &D::shared, R"(, "example": "\"o.mp4\"")", ""),
         "the shared options, option 0, out: runs with no default, so it needs a starter or an "
         "example"},
        {with(D{}, &D::own, R"("fraction": true)", R"("fraction": true, "example": "2.0")"),
         "M's options, option 1, rate: is not run, so the starter leaves it out and it takes no "
         "starter or example"},
        {with(D{}, &D::own, R"({"model": "m")", R"([{"model": "m")"), "M's options: "},
    };
    for (const auto& [documents, expected] : cases) {
        const std::string got = refusal(documents);
        KINOMTL_EXPECT(got.starts_with(expected), "refused with " + expected + "; got: " + got);
    }
}

void check_ltx2() {
    const config::ModelSchema schema = config::read_schema(config::ltx2::schema_files());
    std::size_t shared = 0;
    for (const config::GenerateField& f : schema.fields) {
        shared += f.shared ? 1 : 0;
    }
    KINOMTL_EXPECT(schema.model == "ltx2" && schema.fields.size() == 145 && shared == 18 &&
                       schema.groups.size() == 8 && schema.fields.front().path == "model",
                   "LTX-2's options, 18 of them shared, in eight groups");
}

}  // namespace

int main() {
    return test::run("schema_reader", [] {
        check_read();
        check_refusals();
        check_ltx2();
    });
}
