// The errors KinoMTL reports. Every failure stops the run with a message for the person running
// it; a stop its host asks for ends it as Canceled.
#pragma once

#include <stdexcept>
#include <string_view>

namespace kinomtl {

// A failure that stops the run: invalid input, a Metal call that returned nothing, a GPU error.
class Error : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// A run stopped through its request's stop token. It has removed what it was writing as it
// unwound; what it had finished stays.
class Canceled : public Error {
   public:
    using Error::Error;
};

// A check that stops the run when its condition fails, its message after a prefix naming the
// part that checks. A file declares one, `constexpr Require require("rms_norm: ");`, and checks
// with `require(condition, message)`.
class Require {
   public:
    constexpr Require() noexcept = default;
    explicit constexpr Require(std::string_view prefix) noexcept : prefix_(prefix) {}

    // Throws Error with the prefix and `message` unless `condition` holds.
    void operator()(bool condition, std::string_view message) const {
        if (!condition) {
            fail(message);
        }
    }

   private:
    [[noreturn]] void fail(std::string_view message) const;

    std::string_view prefix_;
};

}  // namespace kinomtl
