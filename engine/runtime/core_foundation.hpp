// Core Foundation objects in C++, for the files that call Apple's C frameworks (CoreFoundation,
// CoreGraphics, ImageIO, CoreVideo) without Objective-C: a reference that a Create or Copy
// function returned, released when its owner goes.
#pragma once

#include <CoreFoundation/CFBase.h>

#include <memory>
#include <type_traits>

namespace kinomtl::runtime {

struct CoreFoundationRelease {
    void operator()(CFTypeRef ref) const noexcept { CFRelease(ref); }
};

// A Core Foundation reference, such as a CFURLRef or a CGImageRef, released when this goes; empty
// for the nullptr a failed Create returns.
template <class Ref>
using Released = std::unique_ptr<std::remove_pointer_t<Ref>, CoreFoundationRelease>;

}  // namespace kinomtl::runtime
