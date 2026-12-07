// An autorelease pool for C++, as @autoreleasepool is for Objective-C++. A C framework can
// autorelease objects inside its calls, as ImageIO does strings and dictionaries, and on a thread
// with no pool they stay until the thread exits; a C++ caller holds one around such calls.
#pragma once

// The runtime functions @autoreleasepool compiles to, listed in Clang's Objective-C ARC
// specification; no SDK header declares them.
extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void* pool);

namespace kinomtl::runtime {

// Drains what is autoreleased while it lives, however its scope ends.
class AutoreleasePool {
   public:
    AutoreleasePool() noexcept : pool_(objc_autoreleasePoolPush()) {}
    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;
    ~AutoreleasePool() { objc_autoreleasePoolPop(pool_); }

   private:
    void* pool_;
};

}  // namespace kinomtl::runtime
