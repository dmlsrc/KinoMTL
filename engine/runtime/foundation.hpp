// Foundation's strings and errors in KinoMTL's terms, for the Objective-C++ files that call Apple's
// frameworks: text to and from NSString as UTF-8, and an error described with the errors under it.
#pragma once

#ifndef __OBJC__
#error "engine/runtime/foundation.hpp is for Objective-C++ files"
#endif

#import <Foundation/Foundation.h>

#include <string>
#include <string_view>

namespace kinomtl::runtime {

NSString* to_ns(std::string_view text);
// The text as UTF-8, or empty for nil.
std::string from_ns(NSString* text);

// The descriptions an error and the errors under it carry, then their domains and codes in order,
// such as "Insufficient Memory [MTL4CommandQueueErrorDomain 1 > MTL4CommandQueueErrorDomain 3 >
// IOGPUCommandQueueErrorDomain 8]". A failed Metal 4 commit or an AVFoundation failure may carry
// its cause only underneath, so the top level alone would name neither the cause nor its code.
std::string describe(NSError* error);

}  // namespace kinomtl::runtime
