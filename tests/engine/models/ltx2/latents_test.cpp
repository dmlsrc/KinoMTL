// LTX's latent geometry: the latent shapes and token counts of four benchmark recipes at both
// stages, their audio latent lengths, the refusal of frame counts and sides the VAE cannot take,
// and each token's positions: the causal VAE's first latent frame covering pixel frame 0 alone and
// every later one eight frames, in seconds at the frame rate; rows and columns of 32 pixels; and
// audio latent frames of four mel frames, the first one alone.
#include "engine/models/ltx2/latents.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using ltx2::VideoLatentShape;

void check_shapes() {
    const struct {
        std::int64_t width, height, frames;
        std::int64_t stage1_tokens, stage2_tokens, audio;
    } recipes[] = {
        {768, 448, 121, 1'344, 5'376, 127},
        {768, 448, 721, 7'644, 30'576, 752},
        {1024, 576, 481, 8'784, 35'136, 502},
        {1024, 576, 721, 13'104, 52'416, 752},
    };
    for (const auto& r : recipes) {
        const std::string name = std::to_string(r.width) + "x" + std::to_string(r.height) + "x" +
                                 std::to_string(r.frames);
        const VideoLatentShape stage2 = ltx2::video_latent_shape(r.frames, r.height, r.width);
        const VideoLatentShape stage1 =
            ltx2::video_latent_shape(r.frames, r.height / 2, r.width / 2);
        KINOMTL_EXPECT(stage1.tokens() == r.stage1_tokens && stage2.tokens() == r.stage2_tokens &&
                           stage2.frames == stage1.frames && stage2.height == 2 * stage1.height &&
                           stage2.width == 2 * stage1.width,
                       name + ": " + std::to_string(stage1.tokens()) + " and " +
                           std::to_string(stage2.tokens()) + " video tokens");
        KINOMTL_EXPECT(ltx2::audio_latent_frames(r.frames, 24.0) == r.audio,
                       name + ": " + std::to_string(ltx2::audio_latent_frames(r.frames, 24.0)) +
                           " audio latent frames");
    }
    int refused = 0;
    for (const auto& [frames, height, width] :
         {std::array<std::int64_t, 3>{120, 448, 768}, std::array<std::int64_t, 3>{121, 100, 768},
          std::array<std::int64_t, 3>{121, 448, 0}}) {
        try {
            ltx2::video_latent_shape(frames, height, width);
        } catch (const Error&) {
            ++refused;
        }
    }
    KINOMTL_EXPECT(refused == 3,
                   "frame counts other than 8k + 1 and sides off the 32-pixel grid "
                   "are refused");
}

void check_positions() {
    // Two latent frames of one row of two columns at 24 fps.
    const std::vector<float> video = ltx2::video_positions({2, 1, 2}, 24.0);
    const float rate = 24.0f;
    // clang-format off: one axis per row
    const std::vector<float> expected = {
        // time: frame 0 is pixel frame 0, frame 1 pixel frames 1 to 9
        0.0f, 1.0f / rate, 0.0f, 1.0f / rate, 1.0f / rate, 9.0f / rate, 1.0f / rate, 9.0f / rate,
        // height
        0.0f, 32.0f, 0.0f, 32.0f, 0.0f, 32.0f, 0.0f, 32.0f,
        // width
        0.0f, 32.0f, 32.0f, 64.0f, 0.0f, 32.0f, 32.0f, 64.0f,
    };
    // clang-format on
    KINOMTL_EXPECT(video == expected, "the video positions of a 2 x 1 x 2 latent");
    const std::vector<float> later = ltx2::video_positions({4, 1, 1}, 25.0);
    KINOMTL_EXPECT(later[6] == 17.0f / 25.0f && later[7] == 25.0f / 25.0f,
                   "latent frame 3 spans pixel frames 17 to 25");

    const std::vector<float> audio = ltx2::audio_positions(3);
    const auto seconds = [](float mel) { return mel * 160.0f / 16000.0f; };
    const std::vector<float> audio_expected = {0.0f,       seconds(1), seconds(1),
                                               seconds(5), seconds(5), seconds(9)};
    KINOMTL_EXPECT(audio == audio_expected,
                   "audio latent frame 0 is mel frame 0 alone, then four mel frames each");
}

}  // namespace

int main() {
    return test::run("latents", [] {
        check_shapes();
        check_positions();
    });
}
