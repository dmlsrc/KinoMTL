#include "kinomtl/text/numbers.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <memory>
#include <system_error>

namespace kinomtl::text {

namespace {

// `text` read whole as std::from_chars reads a T, with syntax and range failures distinct.
template <class T>
std::expected<T, NumberTextError> whole(std::string_view text) {
    if (text.empty()) {
        return std::unexpected(NumberTextError::syntax);
    }
    T value{};
    const auto [end, error] = std::from_chars(text.data(), std::to_address(text.end()), value);
    if (end != std::to_address(text.end()) || error == std::errc::invalid_argument) {
        return std::unexpected(NumberTextError::syntax);
    }
    if (error == std::errc::result_out_of_range) {
        return std::unexpected(NumberTextError::range);
    }
    return value;
}

template <class T>
std::optional<T> optional_number(std::string_view text) {
    const auto value = whole<T>(text);
    return value ? std::optional<T>(*value) : std::nullopt;
}

}  // namespace

bool ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }

std::optional<std::int64_t> integer_text(std::string_view text) {
    return optional_number<std::int64_t>(text);
}

std::optional<std::uint64_t> unsigned_text(std::string_view text) {
    return optional_number<std::uint64_t>(text);
}

std::optional<double> number_text(std::string_view text) { return optional_number<double>(text); }

std::optional<float> float_text(std::string_view text) { return optional_number<float>(text); }

std::expected<double, NumberTextError> read_number_text(std::string_view text) {
    return whole<double>(text);
}

bool fraction_text(std::string_view text) noexcept {
    const std::size_t slash = text.find('/');
    if (slash == std::string_view::npos || slash == 0 || slash + 1 == text.size()) {
        return false;
    }
    const auto all_digits = [](std::string_view part) {
        return std::all_of(part.begin(), part.end(), ascii_digit);
    };
    return all_digits(text.substr(0, slash)) && all_digits(text.substr(slash + 1));
}

std::string shortest(double value) {
    std::array<char, 32> buffer{};
    const auto written = std::to_chars(buffer.data(), std::to_address(buffer.end()), value);
    return std::string(buffer.data(), written.ptr);
}

std::string shortest(float value) {
    std::array<char, 32> buffer{};
    const auto written = std::to_chars(buffer.data(), std::to_address(buffer.end()), value);
    return std::string(buffer.data(), written.ptr);
}

std::string decimal(__int128 value) {
    const bool negative = value < 0;
    unsigned __int128 magnitude = negative ? static_cast<unsigned __int128>(-(value + 1)) + 1
                                           : static_cast<unsigned __int128>(value);
    std::string digits;
    do {
        digits.push_back(static_cast<char>('0' + static_cast<int>(magnitude % 10)));
        magnitude /= 10;
    } while (magnitude != 0);
    if (negative) {
        digits.push_back('-');
    }
    return std::string(digits.rbegin(), digits.rend());
}

}  // namespace kinomtl::text
