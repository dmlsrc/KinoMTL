#include "config/ltx2/known_adapters.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <set>
#include <tuple>
#include <utility>

#include "config/generate_config.hpp"
#include "config/json_data.hpp"
#include "config/ltx2/noise_levels.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/text/json.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

// The file's bytes; #embed is a C23 directive that Clang takes in C++ too.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr unsigned char kAdapters[] = {
#embed "adapters.json"
};
#pragma clang diagnostic pop

using Kind = text::JsonValue::Kind;

using Where = DataWhere;

const std::string& text_of(const text::JsonValue& value, const Where& where) {
    if (!value.is(Kind::string) || value.string().empty()) {
        where.fail("not a nonempty string");
    }
    return value.string();
}

std::vector<std::string> texts_of(const text::JsonValue& value, const Where& where) {
    if (!value.is(Kind::array)) {
        where.fail("not an array");
    }
    std::vector<std::string> out;
    for (const text::JsonValue& item : value.array()) {
        out.push_back(text_of(item, where));
    }
    return out;
}

// A keyword or a size label as a keyword spells it: lowercase letters, digits and dashes, starting
// with a letter or a digit, so that --adapter never reads it as a path.
bool keyword_text(std::string_view name) {
    return !name.empty() && name.front() != '-' && std::ranges::all_of(name, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-';
    });
}

KnownAdapter adapter_of(const text::JsonValue& entry, const Where& where) {
    check_data_keys(entry, where, {"keyword", "title", "repo", "generation"},
                    {"files", "sizes", "base", "exclude", "include", "stage1_strength",
                     "stage2_strength", "draft", "refiner", "refiner_noise"});
    KnownAdapter adapter;
    adapter.keyword = text_of(*entry.find("keyword"), where.at("keyword"));
    const Where here = where.at(adapter.keyword);
    if (!keyword_text(adapter.keyword)) {
        here.fail("a keyword is lowercase letters, digits and dashes");
    }
    adapter.title = text_of(*entry.find("title"), here.at("title"));
    adapter.repo = text_of(*entry.find("repo"), here.at("repo"));
    if (std::ranges::count(adapter.repo, '/') != 1) {
        here.at("repo").fail("not OWNER/NAME");
    }
    const text::JsonValue* files = entry.find("files");
    const text::JsonValue* sizes = entry.find("sizes");
    if ((files == nullptr) == (sizes == nullptr)) {
        here.fail("needs files or sizes, one of them");
    }
    if (files != nullptr) {
        adapter.sizes.push_back({"", texts_of(*files, here.at("files"))});
    } else {
        if (!sizes->is(Kind::array) || sizes->array().empty()) {
            here.at("sizes").fail("not a nonempty array");
        }
        for (const text::JsonValue& size : sizes->array()) {
            check_data_keys(size, here.at("sizes"), {"size", "files"}, {});
            AdapterSize read{text_of(*size.find("size"), here.at("sizes")),
                             texts_of(*size.find("files"), here.at("sizes"))};
            if (!keyword_text(read.label)) {
                here.at("sizes").fail("a size is lowercase letters, digits and dashes");
            }
            adapter.sizes.push_back(std::move(read));
        }
    }
    for (const AdapterSize& size : adapter.sizes) {
        if (size.files.empty()) {
            here.fail("a size without a file");
        }
    }
    const std::string& generation = text_of(*entry.find("generation"), here.at("generation"));
    if (generation != "2.3" && generation != "2.5") {
        here.at("generation").fail("not \"2.3\" or \"2.5\"");
    }
    adapter.generation = generation == "2.3" ? kinomtl::ltx2::ModelGeneration::ltx23
                                             : kinomtl::ltx2::ModelGeneration::ltx25;
    if (const text::JsonValue* base = entry.find("base")) {
        const std::string& named = text_of(*base, here.at("base"));
        adapter.base = named == "distilled"       ? AdapterBase::distilled
                       : named == "dev"           ? AdapterBase::dev
                       : named == "dev-distilled" ? AdapterBase::dev_distilled
                                                  : AdapterBase::any;
        if (adapter.base == AdapterBase::any) {
            here.at("base").fail("not \"distilled\", \"dev\" or \"dev-distilled\"");
        }
    }
    for (const auto& [key, terms] :
         {std::pair{"exclude", &adapter.exclude}, std::pair{"include", &adapter.include}}) {
        if (const text::JsonValue* given = entry.find(key)) {
            *terms = texts_of(*given, here.at(key));
            try {
                kinomtl::ltx2::check_adapter_terms(*terms);
            } catch (const Error& error) {
                here.at(key).fail(error.what());
            }
        }
    }
    for (const auto& [key, strength] : {std::pair{"stage1_strength", &adapter.stage1_strength},
                                        std::pair{"stage2_strength", &adapter.stage2_strength}}) {
        if (const text::JsonValue* given = entry.find(key)) {
            if ((!given->is(Kind::integer) && !given->is(Kind::real)) ||
                !std::isfinite(given->real())) {
                here.at(key).fail("not a finite number");
            }
            *strength = given->real();
        }
    }
    // The values --draft and --refiner name it by, beside their built-in ones.
    for (const auto& [key, value, built_in] :
         {std::tuple{"draft", &adapter.draft, std::initializer_list<std::string_view>{"distilled"}},
          std::tuple{"refiner", &adapter.refiner,
                     std::initializer_list<std::string_view>{"distilled", "sol23", "sol25"}}}) {
        if (const text::JsonValue* given = entry.find(key)) {
            *value = text_of(*given, here.at(key));
            if (!keyword_text(*value) || std::ranges::contains(built_in, *value)) {
                here.at(key).fail("not a value of its own, lowercase letters, digits and dashes");
            }
        }
    }
    if (!adapter.refiner.empty()) {
        const text::JsonValue* noise = entry.find("refiner_noise");
        if (noise == nullptr) {
            here.fail("refines, so it needs refiner_noise, the level its refine starts from");
        }
        adapter.refiner_noise = text_of(*noise, here.at("refiner_noise"));
        if (!ladder_level(adapter.refiner_noise)) {
            here.at("refiner_noise").fail("not a level: high, upper, mid or low");
        }
    } else if (entry.find("refiner_noise") != nullptr) {
        here.fail("does not refine, so it takes no refiner_noise");
    }
    return adapter;
}

}  // namespace

std::vector<KnownAdapter> read_known_adapters(std::string_view json, std::string_view where) {
    const Where file{std::string(where)};
    const text::JsonValue root = text::parse_json(std::as_bytes(std::span(json)));
    check_data_keys(root, file, {"adapters"}, {});
    const text::JsonValue& entries = *root.find("adapters");
    if (!entries.is(Kind::array)) {
        file.at("adapters").fail("not an array");
    }
    std::vector<KnownAdapter> adapters;
    std::set<std::string> keywords, drafts, refiners;
    for (std::size_t i = 0; i < entries.array().size(); ++i) {
        KnownAdapter adapter =
            adapter_of(entries.array()[i], file.at("adapters[" + std::to_string(i) + "]"));
        // Each keyword one adapter's: its own, and its keyword with each size.
        std::vector<std::string> spelled = {adapter.keyword};
        for (const AdapterSize& size : adapter.sizes) {
            if (!size.label.empty()) {
                spelled.push_back(adapter.keyword + "-" + size.label);
            }
        }
        for (const std::string& keyword : spelled) {
            if (!keywords.insert(keyword).second) {
                file.fail("the keyword " + keyword + " names two adapters");
            }
        }
        // And each draft and refiner value one adapter's.
        if (!adapter.draft.empty() && !drafts.insert(adapter.draft).second) {
            file.fail("the draft " + adapter.draft + " names two adapters");
        }
        if (!adapter.refiner.empty() && !refiners.insert(adapter.refiner).second) {
            file.fail("the refiner " + adapter.refiner + " names two adapters");
        }
        adapters.push_back(std::move(adapter));
    }
    return adapters;
}

std::span<const KnownAdapter> known_adapters() {
    static const std::vector<KnownAdapter> adapters = read_known_adapters(
        std::string_view(reinterpret_cast<const char*>(kAdapters), sizeof(kAdapters)),
        "LTX-2's known adapters (adapters.json)");
    return adapters;
}

std::optional<KnownChoice> known_choice(std::string_view keyword) {
    for (const KnownAdapter& adapter : known_adapters()) {
        if (keyword == adapter.keyword) {
            return KnownChoice{&adapter, ""};
        }
        for (const AdapterSize& size : adapter.sizes) {
            if (!size.label.empty() && keyword == adapter.keyword + "-" + size.label) {
                return KnownChoice{&adapter, size.label};
            }
        }
    }
    return std::nullopt;
}

bool is_known_keyword(std::string_view token) {
    return token.find('/') == std::string_view::npos && token.find('.') == std::string_view::npos &&
           known_choice(token).has_value();
}

std::vector<std::string> known_keywords() {
    std::vector<std::string> keywords;
    for (const KnownAdapter& adapter : known_adapters()) {
        keywords.push_back(adapter.keyword);
        for (const AdapterSize& size : adapter.sizes) {
            if (!size.label.empty()) {
                keywords.push_back(adapter.keyword + "-" + size.label);
            }
        }
    }
    std::ranges::sort(keywords);
    return keywords;
}

const KnownAdapter* known_draft_adapter(std::string_view value) {
    for (const KnownAdapter& adapter : known_adapters()) {
        if (!adapter.draft.empty() && value == adapter.draft) {
            return &adapter;
        }
    }
    return nullptr;
}

const KnownAdapter* known_refiner_adapter(std::string_view value) {
    for (const KnownAdapter& adapter : known_adapters()) {
        if (!adapter.refiner.empty() && value == adapter.refiner) {
            return &adapter;
        }
    }
    return nullptr;
}

const KnownAdapter* known_adapter_of_file(const std::filesystem::path& path) {
    const std::string given = path.generic_string();
    for (const KnownAdapter& adapter : known_adapters()) {
        for (const AdapterSize& size : adapter.sizes) {
            for (const std::string& file : size.files) {
                // A PEFT export's file name is every export's, so it counts at its path alone.
                const std::filesystem::path name = std::filesystem::path(file).filename();
                const bool peft = name == "adapter_model.safetensors";
                if (peft ? given == file || given.ends_with("/" + file) : path.filename() == name) {
                    return &adapter;
                }
            }
        }
    }
    return nullptr;
}

FoundAdapter find_known_adapter(const KnownChoice& choice,
                                const kinomtl::ltx2::ModelFileRequest& request,
                                std::string_view asked) {
    const KnownAdapter& adapter = *choice.adapter;
    std::string why_not_cached;
    for (const AdapterSize& size : adapter.sizes) {
        if (!choice.size.empty() && size.label != choice.size) {
            continue;
        }
        const kinomtl::ltx2::RepositoryFile found =
            kinomtl::ltx2::find_repository_file(request, adapter.repo, size.files);
        if (!found.path.empty()) {
            return {found.path, size.label, found.revision};
        }
        why_not_cached = found.why_not_cached;
    }
    std::string what = adapter.title;
    if (!choice.size.empty()) {
        what += ", its " + choice.size + " file,";
    } else if (adapter.sizes.size() > 1) {
        std::vector<std::string> labels;
        for (const AdapterSize& size : adapter.sizes) {
            labels.push_back(size.label);
        }
        what += ", in none of its sizes (" + text::join(labels, ", ") + "),";
    }
    throw ConfigError(std::string(asked) + ": " + what +
                      " was not found beside the named model files or in the cached main "
                      "snapshot of " +
                      adapter.repo + (why_not_cached.empty() ? "" : " (" + why_not_cached + ")") +
                      "; " + known_download_hint(choice) + ", or give its file's path instead");
}

std::string known_download_hint(const KnownChoice& choice) {
    // The size asked for, or the largest, is the one to download.
    const AdapterSize& wanted = *std::ranges::find_if(
        choice.adapter->sizes,
        [&](const AdapterSize& size) { return choice.size.empty() || size.label == choice.size; });
    return kinomtl::ltx2::download_hint(choice.adapter->repo, wanted.files.front());
}

std::optional<std::string> known_adapter_warning(const KnownAdapter& adapter, bool distilled,
                                                 const kinomtl::ltx2::ModelFiles& files) {
    using kinomtl::ltx2::TransformerKind;
    const std::string made = "LTX-" + std::string(generation_name(adapter.generation)) + "'s ";
    std::vector<std::string> off;
    if (files.generation != adapter.generation) {
        off.push_back("this is an LTX-" + std::string(generation_name(files.generation)) + " run");
    }
    const TransformerKind kind = files.transformer_kind;
    const bool bare_dev = kind == TransformerKind::dev && !distilled;
    std::string base;
    switch (adapter.base) {
        case AdapterBase::distilled:
            base =
                made + "distilled transformer, or the dev one with Lightricks' distilled adapter";
            if (bare_dev) {
                off.push_back("its transformer is the dev one without the distilled adapter");
            }
            break;
        case AdapterBase::dev:
            base = made + "dev transformer";
            if (kind == TransformerKind::distilled) {
                off.push_back("its transformer is the distilled one");
            }
            break;
        case AdapterBase::dev_distilled:
            base = made + "dev transformer with Lightricks' distilled adapter";
            if (kind == TransformerKind::distilled) {
                off.push_back("its transformer is the distilled one");
            } else if (bare_dev) {
                off.push_back("its transformer is the dev one without the distilled adapter");
            }
            break;
        case AdapterBase::any:
            base = "LTX-" + std::string(generation_name(adapter.generation));
            break;
    }
    if (off.empty()) {
        return std::nullopt;
    }
    return "Adapter " + adapter.keyword + ", " + adapter.title +
           ", is off its recipe: " + text::join(off, ", and ") + "; it was made for " + base +
           ", so expect other results than its author's";
}

}  // namespace kinomtl::config::ltx2
