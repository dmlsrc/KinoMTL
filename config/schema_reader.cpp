#include "config/schema_reader.hpp"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

namespace {

using Kind = text::JsonValue::Kind;

// Where a message points: the file, and the entry in it.
struct Where {
    std::string text;

    Where at(std::string_view more) const { return {text + ", " + std::string(more)}; }
    [[noreturn]] void fail(std::string_view what) const {
        throw Error(text + ": " + std::string(what));
    }
};

// `object`'s members, which must be exactly `required` and any of `optional`.
void check_keys(const text::JsonValue& object, const Where& where,
                std::initializer_list<std::string_view> required,
                std::initializer_list<std::string_view> optional = {}) {
    if (!object.is(Kind::object)) {
        where.fail("not an object");
    }
    std::set<std::string_view> seen;
    for (const auto& [key, value] : object.members()) {
        const auto listed = [&](std::initializer_list<std::string_view> keys) {
            return std::find(keys.begin(), keys.end(), key) != keys.end();
        };
        if (!listed(required) && !listed(optional)) {
            where.fail("unknown key \"" + key + "\"");
        }
        if (!seen.insert(key).second) {
            where.fail("key \"" + key + "\" twice");
        }
    }
    for (const std::string_view key : required) {
        if (!seen.contains(key)) {
            where.fail("no key \"" + std::string(key) + "\"");
        }
    }
}

const text::JsonValue& member(const text::JsonValue& object, std::string_view key) {
    return *object.find(key);
}

const std::string& text(const text::JsonValue& value, const Where& where) {
    if (!value.is(Kind::string)) {
        where.fail("not a string");
    }
    return value.string();
}

// A string, or "" for null.
std::string text_or_empty(const text::JsonValue& value, const Where& where) {
    return value.is(Kind::null) ? std::string() : text(value, where);
}

bool flag(const text::JsonValue& value, const Where& where) {
    if (!value.is(Kind::boolean)) {
        where.fail("not true or false");
    }
    return value.boolean();
}

std::vector<std::string> texts(const text::JsonValue& value, const Where& where) {
    if (!value.is(Kind::array)) {
        where.fail("not an array");
    }
    std::vector<std::string> out;
    for (const text::JsonValue& item : value.array()) {
        out.push_back(text(item, where));
    }
    return out;
}

double number(const text::JsonValue& value, const Where& where) {
    if (!value.is(Kind::integer) && !value.is(Kind::real)) {
        where.fail("not a number");
    }
    return value.real();
}

// `name` among `names`, each with its value.
template <class T>
T named(const text::JsonValue& value, const Where& where,
        std::initializer_list<std::pair<std::string_view, T>> names) {
    const std::string& name = text(value, where);
    for (const auto& [candidate, result] : names) {
        if (candidate == name) {
            return result;
        }
    }
    where.fail("\"" + name + "\" names nothing here");
}

// The enumerator that `name_of` (field.hpp) names as `value` does. Every value of the enum's
// type is tried, since only `name_of` spells an enumerator's name.
template <class T>
T named(const text::JsonValue& value, const Where& where) {
    const std::string& name = text(value, where);
    for (unsigned i = 0; i <= unsigned{std::numeric_limits<std::underlying_type_t<T>>::max()};
         ++i) {
        const T candidate = static_cast<T>(i);
        if (const std::string_view spelled = name_of(candidate);
            !spelled.empty() && spelled == name) {
            return candidate;
        }
    }
    where.fail("\"" + name + "\" names nothing here");
}

// A name as options and record items take one: a lowercase letter, then lowercase letters, digits
// and underscores.
bool valid_name(std::string_view name) {
    return !name.empty() && name.front() >= 'a' && name.front() <= 'z' &&
           std::all_of(name.begin(), name.end(), [](char c) {
               return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
           });
}

std::string upper(std::string_view name) {
    std::string out(name);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](char c) { return c >= 'a' && c <= 'z' ? static_cast<char>(c - 32) : c; });
    return out;
}

// Whether a record's item flag gives its member `name`: its path, or for a record that takes one,
// its name, such as a known adapter's keyword; every other member has a flag of its own.
bool item_gives(std::string_view name) { return name == "path" || name == "name"; }

// --name, a name's flag: its underscores as dashes.
std::string flag_of(std::string_view name) {
    std::string out = "--";
    for (const char c : name) {
        out.push_back(c == '_' ? '-' : c);
    }
    return out;
}

// One option's declaration, a shared one's or the model's own: its record read, then its flags and
// its variable spelled from its name.
GenerateField option_of(const text::JsonValue& record, const Where& where, bool shared,
                        std::string_view model) {
    check_keys(record, where, {"name", "type", "takes", "default"},
               {"nullable",
                "choices",
                "minimum",
                "maximum",
                "exclusive_minimum",
                "suffixes",
                "expand_home",
                "fraction",
                "source_only",
                "repeated",
                "strip",
                "multiline",
                "stringify_large_int",
                "drop_when_none",
                "record",
                "variable",
                "restart",
                "locked_at_restart",
                "value",
                "reason",
                "metavar",
                "help",
                "starter",
                "example"});
    GenerateField field;
    field.shared = shared;
    field.path = text(member(record, "name"), where.at("name"));
    if (!valid_name(field.path)) {
        where.fail("\"" + field.path +
                   "\" is no name: a lowercase letter, then lowercase letters, "
                   "digits and underscores");
    }
    const Where here = where.at(field.path);
    const auto optional = [&](std::string_view key) { return record.find(key); };
    const auto boolean = [&](std::string_view key) {
        const text::JsonValue* value = optional(key);
        return value != nullptr && flag(*value, here.at(key));
    };
    field.type = named<FieldType>(member(record, "type"), here.at("type"));
    using S = FieldSupport;
    field.support = named<S>(member(record, "takes"), here.at("takes"));
    field.default_toml = text_or_empty(member(record, "default"), here.at("default"));
    field.nullable = boolean("nullable");
    if (const text::JsonValue* choices = optional("choices")) {
        field.choices = texts(*choices, here.at("choices"));
    }
    if (const text::JsonValue* minimum = optional("minimum")) {
        field.minimum = number(*minimum, here.at("minimum"));
    }
    if (const text::JsonValue* maximum = optional("maximum")) {
        field.maximum = number(*maximum, here.at("maximum"));
    }
    field.exclusive_minimum = boolean("exclusive_minimum");
    if (const text::JsonValue* suffixes = optional("suffixes")) {
        field.suffixes = texts(*suffixes, here.at("suffixes"));
    }
    field.fraction = boolean("fraction");
    if (field.fraction && field.type != FieldType::number) {
        here.fail("is not a number, so it takes no fraction");
    }
    field.expand_home = boolean("expand_home");
    if (field.expand_home && field.type != FieldType::path) {
        here.fail("is not a path, so it takes no expand_home");
    }
    field.source_only = boolean("source_only");
    field.repeated = boolean("repeated");
    if (field.repeated && field.type != FieldType::texts) {
        here.fail("is not a list of texts, so it is not repeated");
    }
    field.strip = boolean("strip");
    field.multiline = boolean("multiline");
    field.stringify_large_int = boolean("stringify_large_int");
    field.drop_when_none = boolean("drop_when_none");
    const bool records = field.type == FieldType::images || field.type == FieldType::adapters;
    // The boolean members whose --no- spelling the command line also takes.
    std::vector<std::string> negatable;
    // Each member flag's value name and help, by its member, for the help to list.
    std::map<std::string, MemberFlag, std::less<>> described;
    if (const text::JsonValue* entry = optional("record")) {
        if (!records) {
            here.fail("holds no records, so it takes no record");
        }
        const Where at = here.at("record");
        check_keys(*entry, at, {"item", "members", "required"}, {"negatable", "member_flags"});
        field.record_item = text(member(*entry, "item"), at.at("item"));
        if (!valid_name(field.record_item)) {
            at.fail("\"" + field.record_item + "\" is no name");
        }
        field.record_members = texts(member(*entry, "members"), at.at("members"));
        field.record_required = texts(member(*entry, "required"), at.at("required"));
        // Every member but the path and the name, which the item flag gives, has a flag of its own.
        const auto flag_sets = [&](const std::string& name) {
            return !item_gives(name) && std::ranges::contains(field.record_members, name);
        };
        if (const text::JsonValue* names = entry->find("negatable")) {
            negatable = texts(*names, at.at("negatable"));
            for (const std::string& name : negatable) {
                if (!flag_sets(name)) {
                    at.at("negatable").fail("\"" + name + "\" is no member a flag sets");
                }
            }
        }
        // Each member flag's value name and help, which a running record gives for every one.
        const Where flags_at = at.at("member_flags");
        if (const text::JsonValue* flags = entry->find("member_flags")) {
            if (!flags->is(Kind::object)) {
                flags_at.fail("not an object");
            }
            for (const auto& [name, value] : flags->members()) {
                if (!flag_sets(name)) {
                    flags_at.fail("\"" + name + "\" is no member a flag sets");
                }
                if (described.contains(name)) {
                    flags_at.fail("key \"" + name + "\" twice");
                }
                const Where in = flags_at.at(name);
                check_keys(value, in, {"metavar", "help"});
                described[name] = {.metavar = text(member(value, "metavar"), in.at("metavar")),
                                   .help = text(member(value, "help"), in.at("help"))};
            }
        }
        for (const std::string& name : field.record_members) {
            if (field.support == S::runs && flag_sets(name) && !described.contains(name)) {
                flags_at.fail("runs, so " + name + " needs metavar and help");
            }
        }
    } else if (records) {
        here.fail("holds records, so it needs a record");
    }
    // How KinoMTL takes it: one value with that value and its reason; a running option with its
    // help.
    const text::JsonValue* value = optional("value");
    const text::JsonValue* reason = optional("reason");
    if (field.support == S::one_value) {
        if (value == nullptr || reason == nullptr) {
            here.fail("takes one value, so it needs value and reason");
        }
        field.fixed = text_or_empty(*value, here.at("value"));
        field.reason = text(*reason, here.at("reason"));
    } else if (value != nullptr || reason != nullptr) {
        here.fail("takes more than one value, so it takes no value or reason");
    }
    const text::JsonValue* metavar = optional("metavar");
    const text::JsonValue* help = optional("help");
    if (field.support == S::runs && (metavar == nullptr || help == nullptr)) {
        here.fail("runs, so it needs metavar and help");
    }
    if (metavar != nullptr) {
        field.metavar = text(*metavar, here.at("metavar"));
    }
    if (help != nullptr) {
        field.help = text(*help, here.at("help"));
    }
    // The starter's values: a running option's alone; one without a default and no switch, which
    // the starter shows at another, needs one.
    const text::JsonValue* starter = optional("starter");
    const text::JsonValue* example = optional("example");
    if (field.support != S::runs && (starter != nullptr || example != nullptr)) {
        here.fail("is not run, so the starter leaves it out and it takes no starter or example");
    }
    if (starter != nullptr) {
        field.starter = text(*starter, here.at("starter"));
    }
    if (example != nullptr) {
        field.example = text(*example, here.at("example"));
    }
    if (field.support == S::runs && field.default_toml.empty() && field.starter.empty() &&
        field.example.empty() && field.type != FieldType::boolean) {
        here.fail("runs with no default, so it needs a starter or an example");
    }
    // At a restart: a shared option open or locked at every stage; a model's own by its stages.
    if (const text::JsonValue* locked = optional("locked_at_restart")) {
        if (!shared) {
            here.fail("is the model's own, so its stages say how a restart takes it");
        }
        field.restart.push_back(
            {"", StageMode::locked, text(*locked, here.at("locked_at_restart"))});
    }
    if (const text::JsonValue* policies = optional("restart")) {
        if (shared) {
            here.fail("is shared, so no model's stage names how a restart takes it");
        }
        const Where at = here.at("restart");
        if (!policies->is(Kind::object)) {
            at.fail("not an object");
        }
        for (const auto& [stage, policy] : policies->members()) {
            const Where in = at.at(stage);
            check_keys(policy, in, {"mode", "reason"});
            using M = StageMode;
            const StageMode mode =
                named<M>(member(policy, "mode"), in.at("mode"),
                         {{"locked", M::locked}, {"ignored", M::ignored}, {"refused", M::refused}});
            field.restart.push_back({stage, mode, text(member(policy, "reason"), in.at("reason"))});
        }
    }
    // The flags and the variable, spelled from the name.
    switch (field.type) {
        case FieldType::boolean:
            field.action = FieldAction::boolean;
            field.flags = {flag_of(field.path), "--no-" + flag_of(field.path).substr(2)};
            field.false_flags = {field.flags.back()};
            break;
        case FieldType::seed:
        case FieldType::seeds:
            field.action = FieldAction::seed;
            field.flags = {flag_of(field.path)};
            break;
        case FieldType::images:
        case FieldType::adapters:
            field.action = FieldAction::record;
            field.flags = {flag_of(field.record_item)};
            for (const std::string& name : field.record_members) {
                if (!item_gives(name)) {
                    field.flags.push_back(flag_of(field.record_item + "_" + name));
                    if (const auto found = described.find(name); found != described.end()) {
                        field.member_flags.push_back(found->second);
                        field.member_flags.back().flag = field.flags.back();
                    }
                }
            }
            for (const std::string& name : negatable) {
                field.flags.push_back("--no-" + flag_of(field.record_item + "_" + name).substr(2));
                field.false_flags.push_back(field.flags.back());
            }
            break;
        default:
            field.action = field.repeated ? FieldAction::append : FieldAction::store;
            field.flags = {flag_of(field.path)};
    }
    if (const text::JsonValue* variable = optional("variable")) {
        field.variable = text_or_empty(*variable, here.at("variable"));
    } else {
        field.variable =
            (shared ? std::string(kSharedEnvironmentPrefix) : environment_prefix(model)) +
            upper(field.path);
    }
    return field;
}

text::JsonValue parse(std::span<const std::byte> bytes, const Where& where) {
    try {
        return text::parse_json(bytes);
    } catch (const Error& error) {
        where.fail(error.what());
    }
}

const std::vector<text::JsonValue>& array_of(const text::JsonValue& value, const Where& where) {
    if (!value.is(Kind::array)) {
        where.fail("not an array");
    }
    return value.array();
}

}  // namespace

std::string environment_prefix(std::string_view model) {
    return std::string(kSharedEnvironmentPrefix) + upper(model) + "_";
}

ModelSchema read_schema(const SchemaFiles& files) {
    const Where model_where{std::string(files.model) + "'s options"};
    const text::JsonValue own = parse(files.options, model_where);
    check_keys(own, model_where, {"model", "stages", "layout", "implications", "options"});
    ModelSchema schema;
    schema.model = text(member(own, "model"), model_where.at("model"));
    if (!valid_name(schema.model)) {
        model_where.fail("\"" + schema.model + "\" is no model name");
    }
    schema.stages = texts(member(own, "stages"), model_where.at("stages"));
    const Where shared_where{"the shared options"};
    const text::JsonValue shared = parse(files.shared, shared_where);
    check_keys(shared, shared_where, {"options"});

    // Every option by name: the shared ones, then the model's own.
    std::map<std::string, GenerateField, std::less<>> options;
    const std::string model_prefix = schema.model + "_";
    const auto read = [&](const text::JsonValue& document, const Where& where, bool is_shared) {
        const std::vector<text::JsonValue>& records =
            array_of(member(document, "options"), where.at("options"));
        for (std::size_t i = 0; i < records.size(); ++i) {
            GenerateField field = option_of(records[i], where.at("option " + std::to_string(i)),
                                            is_shared, schema.model);
            const Where here = where.at(field.path);
            if (is_shared && field.path.starts_with(model_prefix)) {
                here.fail("begins with " + model_prefix + ", so its variable reads as " +
                          schema.model + "'s own");
            }
            for (const StagePolicy& policy : field.restart) {
                if (!policy.stage.empty() && std::find(schema.stages.begin(), schema.stages.end(),
                                                       policy.stage) == schema.stages.end()) {
                    here.fail("a restart policy for " + policy.stage + ", which is no stage of " +
                              schema.model);
                }
            }
            const auto found = options.find(field.path);
            if (found != options.end()) {
                here.fail(found->second.shared && !is_shared ? "is a shared option's name"
                                                             : "is declared twice");
            }
            options.emplace(field.path, std::move(field));
        }
    };
    read(shared, shared_where, true);
    read(own, model_where, false);

    // The layout: every option once, in its groups.
    const Where layout_where = model_where.at("layout");
    std::set<std::string> listed;
    for (const text::JsonValue& entry : array_of(member(own, "layout"), layout_where)) {
        check_keys(entry, layout_where, {"group", "options"}, {"help"});
        OptionGroup group;
        group.title = text(member(entry, "group"), layout_where.at("group"));
        const Where where = layout_where.at(group.title);
        if (std::any_of(schema.groups.begin(), schema.groups.end(),
                        [&](const OptionGroup& g) { return g.title == group.title; })) {
            where.fail("is a group twice");
        }
        if (const text::JsonValue* help = entry.find("help")) {
            group.help = text(*help, where.at("help"));
        }
        group.names = texts(member(entry, "options"), where.at("options"));
        for (const std::string& name : group.names) {
            const auto found = options.find(name);
            if (found == options.end()) {
                where.fail(name + " is not declared");
            }
            if (!listed.insert(name).second) {
                where.fail(name + " is listed twice");
            }
            schema.fields.push_back(found->second);
        }
        schema.groups.push_back(std::move(group));
    }
    for (const auto& [name, field] : options) {
        if (!listed.contains(name)) {
            layout_where.fail(name + " is in no group");
        }
    }

    const Where implications_where = model_where.at("implications");
    const auto declared = [&](const text::JsonValue& value, const Where& where) {
        const std::string& name = text(value, where);
        if (!options.contains(name)) {
            where.fail(name + " is not declared");
        }
        return name;
    };
    const std::vector<text::JsonValue>& implications =
        array_of(member(own, "implications"), implications_where);
    for (std::size_t i = 0; i < implications.size(); ++i) {
        const text::JsonValue& entry = implications[i];
        const Where where = implications_where.at("implication " + std::to_string(i));
        check_keys(entry, where, {"trigger", "value", "implies"});
        Implication implication;
        implication.trigger = declared(member(entry, "trigger"), where.at("trigger"));
        implication.value = text::from_json(member(entry, "value"));
        const std::vector<text::JsonValue>& implies =
            array_of(member(entry, "implies"), where.at("implies"));
        for (std::size_t j = 0; j < implies.size(); ++j) {
            const Where implied = where.at("implied " + std::to_string(j));
            check_keys(implies[j], implied, {"name", "value"});
            implication.implies.emplace_back(
                declared(member(implies[j], "name"), implied.at("name")),
                text::from_json(member(implies[j], "value")));
        }
        schema.implications.push_back(std::move(implication));
    }
    return schema;
}

}  // namespace kinomtl::config
