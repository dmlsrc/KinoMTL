#include "engine/runtime/foundation.hpp"

#include <vector>

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

namespace {

// Adds `error` and the errors under it (NSUnderlyingErrorKey, then NSMultipleUnderlyingErrorsKey)
// to `chain` depth first, each error once.
void collect_errors(NSError* error, std::vector<NSError*>& chain, int depth) {
    if (error == nil || depth > 8) {
        return;
    }
    for (NSError* seen : chain) {
        id seen_text = seen.userInfo[NSLocalizedDescriptionKey];
        id text = error.userInfo[NSLocalizedDescriptionKey];
        const bool same_text = (seen_text == nil && text == nil) || [seen_text isEqual:text];
        if (seen == error ||
            ([seen.domain isEqualToString:error.domain] && seen.code == error.code && same_text)) {
            return;
        }
    }
    chain.push_back(error);
    id under = error.userInfo[NSUnderlyingErrorKey];
    if ([under isKindOfClass:[NSError class]]) {
        collect_errors(under, chain, depth + 1);
    }
    id many = error.userInfo[NSMultipleUnderlyingErrorsKey];
    if ([many isKindOfClass:[NSArray class]]) {
        for (id item in (NSArray*)many) {
            if ([item isKindOfClass:[NSError class]]) {
                collect_errors(item, chain, depth + 1);
            }
        }
    }
}

}  // namespace

NSString* to_ns(std::string_view text) {
    return [[NSString alloc] initWithBytes:text.data()
                                    length:text.size()
                                  encoding:NSUTF8StringEncoding];
}

std::string from_ns(NSString* text) {
    const char* utf8 = text.UTF8String;
    return utf8 != nullptr ? std::string(utf8) : std::string();
}

// A real out-of-memory failure on the M1 Max arrived as MTL4CommandQueueErrorDomain 1 with no
// description of its own (code 1 reads as Timeout in that enum), over "Insufficient Memory (...)"
// (code 3), over IOGPUCommandQueueErrorDomain 8.
std::string describe(NSError* error) {
    if (error == nil) {
        return "no error description";
    }
    std::vector<NSError*> chain;
    collect_errors(error, chain, 0);
    std::string text;
    std::string codes;
    for (NSError* item : chain) {
        id own = item.userInfo[NSLocalizedDescriptionKey];
        if ([own isKindOfClass:[NSString class]] && [own length] > 0) {
            text += (text.empty() ? "" : "; ") + from_ns(own);
        }
        codes +=
            (codes.empty() ? "" : " > ") + from_ns(item.domain) + " " + std::to_string(item.code);
    }
    if (text.empty()) {
        text = from_ns(error.localizedDescription);
    }
    return text + " [" + codes + "]";
}

}  // namespace kinomtl::runtime
