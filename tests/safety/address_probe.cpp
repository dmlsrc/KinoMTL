#include <cstddef>
#include <limits>
#include <memory>

// Intentional unsafe access: the caller owns one int. Index 1 must reach the ASan heap redzone
// without a libc++ bounds check taking over the control. Keep the read out of the caller's
// optimizer.
#pragma clang unsafe_buffer_usage begin
[[gnu::noinline]] int read_probe(const int* value, std::size_t index) { return value[index]; }
#pragma clang unsafe_buffer_usage end

int main(int argc, char**) {
    if (argc < 1 || argc > 3) {
        return 2;
    }
    if (argc == 3) {
        const volatile int value = std::numeric_limits<int>::max();
        const volatile int sum = value + (argc - 2);
        return sum == value ? 0 : 3;
    }
    const auto value = std::make_unique<int>(7);
    const volatile int result = read_probe(value.get(), static_cast<std::size_t>(argc - 1));
    return argc == 1 && result != 7 ? 3 : 0;
}
