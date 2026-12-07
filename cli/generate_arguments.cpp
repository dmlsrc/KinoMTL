#include "cli/generate_arguments.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/options.hpp"
#include "cli/usage.hpp"
#include "config/admission.hpp"
#include "config/grammars.hpp"
#include "config/model.hpp"
#include "config/option_text.hpp"
#include "config/value_paths.hpp"

namespace kinomtl::cli {

namespace {

// Each record collection's reader, the model's, made when a flag first gives the collection.
using Records =
    std::vector<std::pair<const config::GenerateField*, std::unique_ptr<config::RecordReader>>>;

// `text` as `field`'s value, refused as a usage error that names `flag`.
text::Value read_value(const config::Model& model, const config::GenerateField& field,
                       const std::string& flag, std::string_view text) {
    try {
        return config::option_text_value(model, field, text);
    } catch (const config::OptionTextError& error) {
        throw UsageError(flag + " " + error.what());
    } catch (const config::GrammarError& error) {
        throw UsageError(flag + ": " + error.message);
    }
}

// A flag that sets `field` to `on`, whatever spelling of it the command line gives.
Option switch_option(const std::string& flag, const config::GenerateField& field, bool on,
                     config::CommandLine& line) {
    return {.name = flag, .help = field.help, .set = [&line, &field, on](bool) {
                config::set_at(line.layer, field.path, text::Value::from_bool(on));
            }};
}

// `field`'s value option spelled `flag`, its text read by `read`.
Option value_option(const std::string& flag, const config::GenerateField& field,
                    std::function<void(std::string_view)> read) {
    return value(flag, field.metavar.empty() ? "VALUE" : field.metavar, field.help,
                 std::move(read));
}

// `flag` and its text read into `field`'s records, by the model's reader, made when a flag first
// gives the collection.
void read_record(const config::Model& model, const config::GenerateField& field, Records& records,
                 const std::string& flag, std::string_view text) {
    const auto found = std::find_if(records.begin(), records.end(),
                                    [&](const auto& record) { return record.first == &field; });
    config::RecordReader* reader = found == records.end() ? nullptr : found->second.get();
    if (reader == nullptr) {
        std::unique_ptr<config::RecordReader> made =
            model.parts().record_reader != nullptr ? model.parts().record_reader(field) : nullptr;
        if (made == nullptr) {
            config::fail(config::kCommandLine, field.path + " is not implemented: " + field.reason);
        }
        reader = made.get();
        records.emplace_back(&field, std::move(made));
    }
    try {
        reader->read(flag, text);
    } catch (const UsageError&) {
        throw;
    } catch (const Error& error) {
        // The reader names the flag first, as "FLAG: message".
        throw UsageError(error.what());
    }
}

// The options `model`'s fields declare, each spelling of each, read into `line` and `records`;
// and the invocation's controls, which every model's command takes.
std::vector<Option> model_options(const config::Model& model, config::CommandLine& line,
                                  Records& records) {
    std::vector<Option> options;
    for (const config::GenerateField& field : model.fields()) {
        const std::vector<std::string>& flags = field.flags;
        switch (field.action) {
            case config::FieldAction::store:
                for (const std::string& flag : flags) {
                    options.push_back(value_option(
                        flag, field, [&model, &field, &line, flag](std::string_view text) {
                            config::set_at(line.layer, field.path,
                                           read_value(model, field, flag, text));
                        }));
                }
                break;
            case config::FieldAction::append:
                // Each occurrence one more item, its value whole: a list the command line gives
                // one item at a time.
                for (const std::string& flag : flags) {
                    options.push_back(
                        value_option(flag, field, [&field, &line](std::string_view text) {
                            std::vector<text::Value> items;
                            if (const text::Value* now = config::value_at(line.layer, field.path);
                                now != nullptr && now->is(config::VKind::array)) {
                                items = now->items();
                            }
                            items.push_back(text::Value::from_string(std::string(text)));
                            config::set_at(line.layer, field.path,
                                           text::Value::make_array(std::move(items)));
                        }));
                }
                break;
            case config::FieldAction::boolean:
                for (const std::string& flag : flags) {
                    const bool off = std::find(field.false_flags.begin(), field.false_flags.end(),
                                               flag) != field.false_flags.end();
                    options.push_back(switch_option(flag, field, !off, line));
                }
                break;
            case config::FieldAction::seed:
                // --seed and --seeds alike: one seed into the seed field, several into the seeds
                // field, the other cleared, so the last given wins.
                for (const std::string& flag : flags) {
                    options.push_back(
                        value_option(flag, field, [&model, &line, flag](std::string_view text) {
                            std::vector<std::uint64_t> seeds;
                            try {
                                seeds = config::seeds_text(text);
                            } catch (const config::OptionTextError& error) {
                                throw UsageError(flag + " " + error.what());
                            }
                            const std::string& one =
                                model.field_of_type(config::FieldType::seed).path;
                            const std::string& several =
                                model.field_of_type(config::FieldType::seeds).path;
                            line.layer.erase(one);
                            line.layer.erase(several);
                            if (seeds.size() == 1) {
                                config::set_at(line.layer, one,
                                               text::Value::from_integer(seeds.front()));
                                return;
                            }
                            std::vector<text::Value> items;
                            for (const std::uint64_t seed : seeds) {
                                items.push_back(text::Value::from_integer(seed));
                            }
                            config::set_at(line.layer, several,
                                           text::Value::make_array(std::move(items)));
                        }));
                }
                break;
            case config::FieldAction::record:
                // The first flag starts a record. A member with no metavar is a switch, and
                // its --no- spelling reads as false.
                for (const std::string& flag : flags) {
                    const bool off = std::ranges::contains(field.false_flags, flag);
                    const auto member =
                        std::ranges::find(field.member_flags, flag, &config::MemberFlag::flag);
                    if (off || (member != field.member_flags.end() && member->metavar.empty())) {
                        options.push_back({.name = flag,
                                           .help = field.help,
                                           .set = [&model, &field, &records, flag, off](bool) {
                                               read_record(model, field, records, flag,
                                                           off ? "false" : "true");
                                           }});
                    } else {
                        options.push_back(value_option(
                            flag, field, [&model, &field, &records, flag](std::string_view text) {
                                read_record(model, field, records, flag, text);
                            }));
                    }
                }
                break;
        }
    }
    // --config's file the bootstrap read before the rest of the command line.
    options.push_back(value("--config", "FILE", "", [](std::string_view) {}));
    options.push_back(value("--set", "KEY=VALUE", "",
                            [&line](std::string_view text) { line.sets.emplace_back(text); }));
    options.push_back(
        {.name = "--print-config", .set = [&line](bool) { line.print_config = true; }});
    options.push_back(value("--save-config", "PATH", "", [&line](std::string_view text) {
        line.save_config = std::string(text);
    }));
    options.push_back(
        {.name = "--only-non-defaults", .set = [&line](bool) { line.only_non_defaults = true; }});
    return options;
}

// The bootstrap's selection: --config, --model and --set read before the rest of the command line,
// each the last given, its value after its "=" or the next argument unless that is a flag, up
// to a --.
config::Selection read_selection(std::span<const std::string_view> args) {
    config::Selection selection;
    for (std::size_t i = 0; i < args.size() && args[i] != "--"; ++i) {
        const std::string_view argument = args[i];
        const std::size_t equals = argument.find('=');
        const std::string_view name = argument.substr(0, equals);
        if (name != "--config" && name != "--model" && name != "--set") {
            continue;
        }
        std::string value;
        if (equals != std::string_view::npos) {
            value = argument.substr(equals + 1);
        } else if (i + 1 < args.size() && !args[i + 1].starts_with("--")) {
            value = args[++i];
        } else {
            throw config::ConfigError(
                "model selection: " + std::string(name) + " needs a value" +
                (i + 1 < args.size() ? ", not the flag " + std::string(args[i + 1]) : ""));
        }
        if (name == "--set") {
            selection.sets.push_back(std::move(value));
        } else {
            (name == "--config" ? selection.config : selection.model) = std::move(value);
        }
    }
    return selection;
}

}  // namespace

config::CommandLine read_command_line(const config::Model& model,
                                      std::span<const std::string_view> arguments) {
    config::CommandLine line;
    Records records;
    const std::vector<Option> options = model_options(model, line, records);
    const std::vector<std::string_view> positionals = parse(model.name(), arguments, options);
    if (!positionals.empty()) {
        throw UsageError(model.name() + " takes options only, not " +
                         std::string(positionals.front()));
    }
    for (auto& [field, reader] : records) {
        if (reader->edits()) {
            line.edits.emplace_back(field->path, std::move(reader));
        } else {
            config::set_at(line.layer, field->path, reader->value());
        }
    }
    return line;
}

config::Bootstrap select_model(std::span<const std::string_view> arguments, bool tolerant) {
    try {
        return config::read_bootstrap(read_selection(arguments));
    } catch (const config::ConfigError&) {
        if (!tolerant) {
            throw;
        }
    }
    config::Bootstrap fallback;
    fallback.model = config::default_model();
    return fallback;
}

config::GenerateConfiguration compose_generate(std::span<const std::string_view> arguments) {
    if (help_asked(arguments)) {
        throw HelpRequest{};
    }
    config::Bootstrap bootstrap = config::read_bootstrap(read_selection(arguments));
    const config::Model& model = config::model_named(bootstrap.model);
    const config::CommandLine line = read_command_line(model, arguments);
    return config::compose_generate(model, std::move(bootstrap), line);
}

}  // namespace kinomtl::cli
