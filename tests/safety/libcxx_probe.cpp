// A runtime index distinguishes a valid access from one just outside the container's size.
// The invalid index stays inside allocated storage; only the library's contract check traps.
#include <cstddef>
#ifdef KINOMTL_SPAN_PROBE
#include <array>
#include <span>
#else
#include <vector>
#endif

int main(int argc, char**) {
    if (argc != 1 && argc != 2) {
        return 2;
    }
    const auto index = static_cast<std::size_t>(argc - 1);
#ifdef KINOMTL_SPAN_PROBE
    std::array<int, 2> storage{7, 9};
    const auto values = std::span(storage).first(1);
#else
    std::vector<int> values{7, 9};
    values.resize(1);
#endif
    const volatile int value = values[index];
    return index == 0 && value != 7 ? 3 : 0;
}
