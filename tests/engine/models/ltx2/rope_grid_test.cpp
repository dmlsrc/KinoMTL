// LTX's split RoPE frequency grid (rope_grid.hpp): the video stream's 4096 features over three axes
// take 682 frequencies from pi / 2 to theta * pi / 2, each computed in double and narrowed to F32,
// and leave two pairs unrotated; the audio stream's 2048 over one axis take 1024 and leave none;
// one frequency per axis is pi / 2 alone.
#include "engine/models/ltx2/rope_grid.hpp"

#include <cmath>
#include <numbers>
#include <string>

#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

void check_grid() {
    const ltx2::RopeGrid video = ltx2::split_rope_grid(4096, 3, 10000.0);
    KINOMTL_EXPECT(video.frequencies.size() == 682 && video.padding == 2,
                   "4096 features over 3 axes take 682 frequencies and leave 2 pairs, not " +
                       std::to_string(video.frequencies.size()) + " and " +
                       std::to_string(video.padding));
    const auto quarter_turn = static_cast<float>(std::numbers::pi / 2);
    const auto last = static_cast<float>(10000.0 * std::numbers::pi / 2);
    KINOMTL_EXPECT(video.frequencies.front() == quarter_turn && video.frequencies.back() == last,
                   "the grid runs from pi / 2 to theta * pi / 2");
    const double middle = std::pow(10000.0, 340.0 / 681.0) * std::numbers::pi / 2;
    KINOMTL_EXPECT(video.frequencies[340] == static_cast<float>(middle),
                   "frequency 340 is theta^(340 / 681) * pi / 2 in double, narrowed to F32");
    const ltx2::RopeGrid audio = ltx2::split_rope_grid(2048, 1, 10000.0);
    KINOMTL_EXPECT(audio.frequencies.size() == 1024 && audio.padding == 0,
                   "2048 features over one axis take 1024 frequencies and leave none");
    const ltx2::RopeGrid single = ltx2::split_rope_grid(8, 3, 10000.0);
    KINOMTL_EXPECT(single.frequencies.size() == 1 && single.frequencies[0] == quarter_turn &&
                       single.padding == 1,
                   "one frequency per axis is pi / 2 alone");
}

}  // namespace

int main() {
    return test::run("rope_grid", [] { check_grid(); });
}
