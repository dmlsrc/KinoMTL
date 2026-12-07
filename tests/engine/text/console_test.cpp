// The text forms the console prints (kinomtl/text/console.hpp): arguments quoted for a shell,
// elapsed times, phase durations, phase summaries and the results alone, and sizes.
#include "kinomtl/text/console.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "kinomtl/text/print.hpp"
#include "tests/support/files.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

void check_printing() {
    const test::TemporaryDirectory directory;
    const auto path = directory.path / "diagnostic.txt";
    using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
    {
        const File output(std::fopen(path.c_str(), "w"), &std::fclose);
        KINOMTL_EXPECT(output != nullptr, "the diagnostic stream opens");
        if (output == nullptr) {
            return;
        }
        text::print(output.get(), "{} {:04d} {:.3f}\n", "value", 7, 1.25);
        text::print(output.get(), "{}", "before\0after");
    }
    const std::string bytes = test::file_text(path);
    KINOMTL_EXPECT(bytes == "value 0007 1.250\nbefore",
                   "type-safe printing keeps diagnostic bytes and C-string termination");

    const File readonly(std::fopen(path.c_str(), "r"), &std::fclose);
    KINOMTL_EXPECT(readonly != nullptr, "the read-only diagnostic stream opens");
    if (readonly == nullptr) {
        return;
    }
    text::print(readonly.get(), "cannot write {:d}\n", 7);
    KINOMTL_EXPECT(std::ferror(readonly.get()) != 0,
                   "a failed diagnostic write returns without interrupting its caller");
}

void check_formats() {
    KINOMTL_EXPECT(text::shell_quote("") == "''" && text::shell_quote("abc") == "abc" &&
                       text::shell_quote("@%+=:,./-_09AZaz") == "@%+=:,./-_09AZaz" &&
                       text::shell_quote("a b") == "'a b'" &&
                       text::shell_quote("it's") == "'it'\"'\"'s'" &&
                       text::shell_quote("a\tb") == "'a\tb'" &&
                       text::shell_quote("caf\xc3\xa9") == "'caf\xc3\xa9'" &&
                       text::shell_quote("$HOME") == "'$HOME'",
                   "arguments quoted for a shell");
    KINOMTL_EXPECT(text::format_elapsed(-1.0) == "0.0s" && text::format_elapsed(0.0) == "0.0s" &&
                       text::format_elapsed(37.25) == "37.3s" &&
                       text::format_elapsed(59.94) == "59.9s" &&
                       text::format_elapsed(59.96) == "1m 0.0s" &&
                       text::format_elapsed(1592.1) == "26m 32.1s" &&
                       text::format_elapsed(3600.0) == "1h 0m 0.0s" &&
                       text::format_elapsed(3725.44) == "1h 2m 5.4s",
                   "elapsed times");
    KINOMTL_EXPECT(text::format_phase(3.6) == "3.6s" && text::format_phase(1.0) == "1.0s" &&
                       text::format_phase(0.018) == "18.0ms" &&
                       text::format_phase(0.9994) == "999.4ms",
                   "phase durations");
    KINOMTL_EXPECT(text::phase_summary("LTX-2: distilled stage 1", 37.33, 8, "step") ==
                           "LTX-2: distilled stage 1: 8 steps in 37.3s (4.666s/step)" &&
                       text::phase_summary("LTX-2: x", 4.9, 1, "step") ==
                           "LTX-2: x: 1 step in 4.9s (4.900s/step)" &&
                       text::phase_summary("LTX-2: decode", 6.0, 3, "tiles") ==
                           "LTX-2: decode: 3 tiles in 6.0s (2.000s/tiles)" &&
                       text::phase_summary("LTX-2: upscale video latent", 0.58) ==
                           "LTX-2: upscale video latent: completed in 580.0ms" &&
                       text::phase_result(96.2, 3, "step") == "3 steps in 96.2s (32.067s/step)" &&
                       text::phase_result(0.5) == "completed in 500.0ms",
                   "phase summaries, and the results alone");
    KINOMTL_EXPECT(text::format_size(0) == "0.0 B" && text::format_size(1023) == "1023.0 B" &&
                       text::format_size(1024) == "1.0 KiB" &&
                       text::format_size(42399107640ull) == "39.5 GiB" &&
                       text::format_size(std::uint64_t{2} << 40) == "2.0 TiB",
                   "sizes");
}

}  // namespace

int main() {
    return kinomtl::test::run("console", [] {
        check_formats();
        check_printing();
    });
}
