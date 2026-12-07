#include "engine/adapters/configuration.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>

#include "engine/runtime/foundation.hpp"
#include "kinomtl/error.hpp"

namespace kinomtl::adapters {

namespace {

constexpr Require require("adapter configuration: ");

// What a compiled match costs against the budget, beside a direct comparison's 1: roughly how
// much slower it is.
constexpr std::size_t kCompiledCost = 100;

// A pattern of letters, digits, '_', '-' and '.', compared directly rather than compiled.
bool plain(std::string_view pattern) {
    return !pattern.empty() && std::ranges::all_of(pattern, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-' || c == '.';
    });
}

bool ascii(std::string_view text) {
    return std::ranges::all_of(text, [](char c) { return static_cast<unsigned char>(c) < 0x80; });
}

// The ASCII characters a regular expression's '.' does not match: line feed, vertical tab, form
// feed and carriage return.
bool line_terminator(char c) { return c >= '\n' && c <= '\r'; }

// \A(?:.*\.)?(?:PATTERN)\z for a plain pattern and an ASCII module, compared directly: the
// pattern's characters at the module's end, each '.' matching any character but a line
// terminator, after nothing or after a '.' that ends a prefix without line terminators.
bool plain_matches(std::string_view pattern, std::string_view module) {
    if (module.size() < pattern.size()) {
        return false;
    }
    const std::string_view tail = module.substr(module.size() - pattern.size());
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == '.' ? line_terminator(tail[i]) : pattern[i] != tail[i]) {
            return false;
        }
    }
    std::string_view prefix = module.substr(0, module.size() - pattern.size());
    if (prefix.empty()) {
        return true;
    }
    if (prefix.back() != '.') {
        return false;
    }
    prefix.remove_suffix(1);
    return std::ranges::none_of(prefix, line_terminator);
}

// A pattern whose matching work KinoMTL can bound: at most 256 characters, no inline flags, at
// most two repetitions, no backreference and no repeated group.
void check_bounded(std::string_view pattern) {
    require(pattern.size() <= 256 && !pattern.contains("(?"),
            "complex module patterns require literal per-target keys");
    int repetitions = 0;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        repetitions += c == '*' || c == '+' || c == '{';
        if (i > 0) {
            require(!(pattern[i - 1] == '\\' && c >= '1' && c <= '9') &&
                        !(pattern[i - 1] == ')' && std::string_view("*+?{").contains(c)),
                    "complex module patterns require literal per-target keys");
        }
    }
    require(repetitions <= 2, "complex module patterns require literal per-target keys");
}

}  // namespace

struct ModulePatterns::Impl {
    std::size_t budget;
    std::size_t spent = 0;
    std::unordered_map<std::string, NSRegularExpression*> compiled;
};

ModulePatterns::ModulePatterns(std::size_t budget) : impl_(std::make_unique<Impl>()) {
    impl_->budget = budget;
}

ModulePatterns::~ModulePatterns() = default;

bool ModulePatterns::matches(std::string_view pattern, std::string_view module) {
    require(pattern.size() <= 256, "complex module patterns require literal per-target keys");
    const bool direct = plain(pattern) && ascii(module);
    impl_->spent += direct ? 1 : kCompiledCost;
    require(impl_->spent <= impl_->budget,
            "matching its module patterns against its targets takes more work than one file "
            "may; use fewer patterns");
    if (direct) {
        return plain_matches(pattern, module);
    }
    @autoreleasepool {
        NSRegularExpression* expression = nil;
        if (const auto found = impl_->compiled.find(std::string(pattern));
            found != impl_->compiled.end()) {
            expression = found->second;
        } else {
            check_bounded(pattern);
            NSError* error = nil;
            expression = [NSRegularExpression
                regularExpressionWithPattern:runtime::to_ns(
                                                 "\\A(?:.*\\.)?(?:" + std::string(pattern) + ")\\z")
                                     options:0
                                       error:&error];
            require(expression != nil, "invalid module pattern: " + runtime::describe(error));
            impl_->compiled.emplace(std::string(pattern), expression);
        }
        NSString* input = runtime::to_ns(module);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        __block bool matched = false;
        __block bool timed_out = false;
        __block bool failed = false;
        [expression enumerateMatchesInString:input
                                     options:NSMatchingReportProgress
                                       range:NSMakeRange(0, input.length)
                                  usingBlock:^(NSTextCheckingResult* result, NSMatchingFlags flags,
                                               BOOL* stop) {
                                    if (flags & NSMatchingInternalError) {
                                        failed = true;
                                        *stop = YES;
                                    } else if (std::chrono::steady_clock::now() >= deadline) {
                                        timed_out = true;
                                        *stop = YES;
                                    } else if (result != nil) {
                                        matched = true;
                                        *stop = YES;
                                    }
                                  }];
        require(!timed_out, "module pattern exceeded its matching budget; use literal keys");
        require(!failed, "module pattern matching failed; use literal keys");
        return matched;
    }
}

bool module_pattern_matches(std::string_view pattern, std::string_view module) {
    ModulePatterns patterns;
    return patterns.matches(pattern, module);
}

}  // namespace kinomtl::adapters
