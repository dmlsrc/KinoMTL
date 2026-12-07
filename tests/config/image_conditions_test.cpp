// `kinomtl`'s image conditions (image_conditions.hpp): the --image shorthand, its paths kept whole
// where a suffix is no number or position, its positions kept in the case typed, one strength or
// each stage's, a third number or a missing path refused; the member flags extending the latest
// record, refused before any --image and on a member set twice; strengths admitted from 0 through
// 1, each refusal naming its member; frame positions first, last and integers, around spaces and in
// any case, resolved against the frames, each frame conditioned once, with the refusals' messages;
// --first-frame-mode; the media-conditioning sidecar's selection; and the plan's line for each
// image.
#include "config/ltx2/image_conditions.hpp"

#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "cli/generate_arguments.hpp"
#include "config/ltx2/binding.hpp"
#include "config/ltx2/options.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;

std::vector<config::ltx2::ImageCondition> images(std::vector<std::string_view> arguments) {
    return config::ltx2::bind_options(cli::compose_generate(arguments)).images;
}

config::ltx2::ImageCondition one(std::string_view shorthand) {
    const std::vector<config::ltx2::ImageCondition> records = images({"--image", shorthand});
    if (records.size() != 1) {
        throw Error("expected one record");
    }
    return records[0];
}

// The message `arguments` are refused with, or "none".
std::string refusal(std::vector<std::string_view> arguments) {
    return test::thrown([&] { config::ltx2::bind_options(cli::compose_generate(arguments)); });
}

bool contains(const std::string& text, std::string_view part) {
    return text.find(part) != std::string::npos;
}

config::ltx2::ImageCondition record(std::string_view path, std::string_view position) {
    config::ltx2::ImageCondition image;
    image.path = std::string(path);
    image.frame_index = std::string(position);
    return image;
}

// The message resolving `positions` against `frames` is refused with, or "none".
std::string position_refusal(const std::vector<std::string>& positions, std::int64_t frames) {
    std::vector<config::ltx2::ImageCondition> records;
    for (const std::string& position : positions) {
        records.push_back(record("a.png", position));
    }
    return test::thrown([&] { resolve_frame_positions(records, frames); });
}

void check_shorthand() {
    const config::ltx2::ImageCondition plain = one("a.png");
    KINOMTL_EXPECT(plain.path == "a.png" && plain.frame_index == "first" && plain.strength == 1.0 &&
                       !plain.stage1_strength && !plain.stage2_strength,
                   "a path alone: frame first, strength 1, no stage strengths");
    const config::ltx2::ImageCondition framed = one("a.png@8:0.8");
    KINOMTL_EXPECT(framed.path == "a.png" && framed.frame_index == "8" && framed.strength == 0.8,
                   "a frame and a strength");
    KINOMTL_EXPECT(one("a.png@8").frame_index == "8" && one("a.png:0.8").strength == 0.8 &&
                       one("a.png:0.8").frame_index == "first",
                   "a frame alone, a strength alone");
    const config::ltx2::ImageCondition staged = one("a.png@16:0.9:0.5");
    KINOMTL_EXPECT(staged.frame_index == "16" && staged.strength == 1.0 &&
                       staged.stage1_strength == 0.9 && staged.stage2_strength == 0.5,
                   "two numbers are the stage strengths alone, the common one left at 1");
    KINOMTL_EXPECT(staged.strength_for_stage(1) == 0.9 && staged.strength_for_stage(2) == 0.5 &&
                       framed.strength_for_stage(1) == 0.8 && framed.strength_for_stage(2) == 0.8,
                   "each stage's strength: its own, else the common one");
    for (const std::string_view path :
         {"photo@2x.png", "shots/take:2.png", "plate@lst", "a.png@ first"}) {
        const config::ltx2::ImageCondition kept = one(path);
        KINOMTL_EXPECT(kept.path == path && kept.frame_index == "first" && kept.strength == 1.0,
                       std::string(path) + " is a path, every character kept");
    }
    KINOMTL_EXPECT(one("plate.png@8").path == "plate.png",
                   "plate.png@8 is plate.png at frame 8, whatever the file system holds");
    for (const std::string_view position :
         {"first", "last", "LAST", "0", "120", "016", "-1", "+1"}) {
        KINOMTL_EXPECT(one("a.png@" + std::string(position)).frame_index == position,
                       std::string(position) + " is kept as typed");
    }
    KINOMTL_EXPECT(one("a.png:1e-1").strength == 0.1 && one("a.png: 0.5").strength == 0.5 &&
                       one("a:b.png:0.25").path == "a:b.png",
                   "a number with an exponent or a leading space; a colon in the path kept");
    const char* home = std::getenv("HOME");
    KINOMTL_EXPECT(home != nullptr && one("~/a.png").path == std::string(home) + "/a.png",
                   "a leading ~ expanded");
}

void check_shorthand_refusals() {
    const std::string takes =
        "--image takes PATH[@FRAME][:STRENGTH] or PATH[@FRAME]:STAGE1:STAGE2, strengths from 0 to "
        "1, not ";
    for (const std::string_view text : {"@8", ":0.5", "@first:0.5:0.5"}) {
        KINOMTL_EXPECT(refusal({"--image", text}) == takes + std::string(text),
                       std::string(text) + " has no path");
    }
    for (const std::string_view text : {"a.png:1:2:3", "a.png@8:0.9:0.7:0.5"}) {
        KINOMTL_EXPECT(refusal({"--image", text}) == takes + std::string(text),
                       std::string(text) + " has three numbers");
    }
    for (const auto& [text, strength] : {std::pair{"a.png:2", "2"},
                                         {"a.png@8:2", "2"},
                                         {"a.png:0.9:2", "2"},
                                         {"a.png:2:0.5", "2"},
                                         {"a.png:-0.5", "-0.5"}}) {
        KINOMTL_EXPECT(refusal({"--image", text}) ==
                           "--image takes strengths from 0 to 1, not " + std::string(strength),
                       std::string(text) + " is outside 0 to 1: " + refusal({"--image", text}));
    }
    KINOMTL_EXPECT(
        refusal({"--image", "a.png", "--image", "b.png:nan"}) ==
                "--image takes strengths from 0 to 1, not nan" &&
            refusal({"--image", "a.png:inf"}) == "--image takes strengths from 0 to 1, not inf",
        "inf and nan are numbers, outside 0 to 1");
    KINOMTL_EXPECT(one("a.png:+0.5").path == "a.png:+0.5" && one("a.png:1_0").path == "a.png:1_0",
                   "a suffix with a plus sign or an underscore is no number, so part of the path");
}

void check_member_flags() {
    const std::vector<config::ltx2::ImageCondition> ordered =
        images({"--image", "first.png", "--image", "last.png@16:0.8"});
    KINOMTL_EXPECT(ordered.size() == 2 && ordered[0].path == "first.png" &&
                       ordered[0].frame_index == "first" && ordered[0].strength == 1.0 &&
                       ordered[1].path == "last.png" && ordered[1].frame_index == "16" &&
                       ordered[1].strength == 0.8,
                   "records in author order");
    const std::vector<config::ltx2::ImageCondition> extended =
        images({"--image", "first.png", "--image", "last.png", "--image-frame-index", "16",
                "--image-strength=0.5"});
    KINOMTL_EXPECT(extended.size() == 2 && extended[0].frame_index == "first" &&
                       extended[0].strength == 1.0 && extended[1].frame_index == "16" &&
                       extended[1].strength == 0.5,
                   "member flags extend the latest record only");
    const std::vector<config::ltx2::ImageCondition> staged =
        images({"--image", "first.png", "--image", "last.png@16", "--image-stage1-strength", "0.9",
                "--image-stage2-strength", "0.5"});
    KINOMTL_EXPECT(!staged[0].stage1_strength && !staged[0].stage2_strength &&
                       staged[1].stage1_strength == 0.9 && staged[1].stage2_strength == 0.5,
                   "the stage member flags");
    for (const std::string_view flag : {"--image-frame-index", "--image-strength",
                                        "--image-stage1-strength", "--image-stage2-strength"}) {
        KINOMTL_EXPECT(
            refusal({flag, "0"}) ==
                std::string(flag) + " sets a member of the latest --image, and none is given",
            std::string(flag) + " before any --image is refused");
    }
    KINOMTL_EXPECT(
        refusal({"--image", "a.png", "--image-strength", "0.5", "--image-strength", "0.6"}) ==
                "--image-strength sets strength twice for the latest --image" &&
            refusal({"--image", "a.png:0.5", "--image-strength", "0.6"}) ==
                "--image-strength sets strength twice for the latest --image" &&
            refusal({"--image", "a.png:0.9:0.5", "--image-stage2-strength", "0.6"}) ==
                "--image-stage2-strength sets stage2_strength twice for the latest "
                "--image" &&
            refusal({"--image", "a.png@8", "--image-frame-index", "9"}) ==
                "--image-frame-index sets frame_index twice for the latest --image",
        "a member set twice, by flags or by the shorthand and a flag");
    KINOMTL_EXPECT(refusal({"--image", "a.png:0.5", "--image-strength", "2"}) ==
                       "--image-strength takes a number from 0 to 1, not 2",
                   "a member's value admitted before it is checked for being set twice");
    KINOMTL_EXPECT(
        refusal({"--image", "a.png", "--image-strength", "half"}) ==
                "--image-strength takes a number from 0 to 1, not half" &&
            refusal({"--image", "a.png", "--image-strength", "+0.5"}) ==
                "--image-strength takes a number from 0 to 1, not +0.5" &&
            refusal({"--image", "a.png", "--image-stage1-strength", "1.5"}) ==
                "--image-stage1-strength takes a number from 0 to 1, not 1.5" &&
            refusal({"--image", "a.png", "--image-frame-index", "middle"}) ==
                "--image-frame-index takes first, last or a signed frame number, not middle" &&
            refusal({"--image", "a.png", "--image-frame-index="}) ==
                "--image-frame-index takes first, last or a signed frame number, not ''",
        "a member's value admitted, with each refusal's message");
    KINOMTL_EXPECT(
        images({"--image", "a.png", "--image-frame-index", " LAST "})[0].frame_index == " LAST ",
        "a position with spaces kept as given");
}

void check_chunk_members() {
    const auto records = images({"--image", "start.png@0", "--no-image-each-chunk", "--image",
                                 "guide.png@0", "--image-each-chunk", "--image-attention-bias",
                                 "-128,0,2.5", "--image", "end.png@last", "--image-each-chunk"});
    if (KINOMTL_EXPECT(records.size() == 3, "each image keeps its own record")) {
        KINOMTL_EXPECT(
            !records[0].each_chunk && records[0].attention_bias.empty() && records[1].each_chunk &&
                records[1].attention_bias == std::vector<double>({-128.0, 0.0, 2.5}) &&
                records[2].each_chunk && records[2].attention_bias.empty() &&
                resolve_frame_positions(records, 17) == std::vector<std::int64_t>({0, 0, 0}),
            "local zero coexists with clip zero and each-chunk last stays symbolic");
    }
    KINOMTL_EXPECT(
        refusal({"--image-each-chunk"}) ==
                "--image-each-chunk sets a member of the latest --image, and none is given" &&
            refusal({"--image", "a.png", "--image-each-chunk", "--no-image-each-chunk"}) ==
                "--no-image-each-chunk sets each_chunk twice for the latest --image" &&
            refusal({"--image", "a.png", "--image-attention-bias", "0,129"})
                .contains("--image-attention-bias takes numbers from -128 to 128"),
        "member switches require a record and set scope once, and biases obey their range");
    const auto before = images({"--auto-duration", "--image", "a.png@-1", "--image", "b.png@-1"});
    KINOMTL_EXPECT(resolve_frame_positions(before, 17) == std::vector<std::int64_t>({-1, -1}),
                   "pre-clip guides may coincide because they occupy no output frame");
}

void check_positions() {
    KINOMTL_EXPECT(config::ltx2::resolve_frame_position("first", 17) == 0 &&
                       config::ltx2::resolve_frame_position("last", 17) == 16 &&
                       config::ltx2::resolve_frame_position("last", 1) == 0 &&
                       config::ltx2::resolve_frame_position(" LAST ", 17) == 16 &&
                       config::ltx2::resolve_frame_position("016", 17) == 16 &&
                       config::ltx2::resolve_frame_position("00", 17) == 0 &&
                       config::ltx2::resolve_frame_position("First", 17) == 0 &&
                       config::ltx2::resolve_frame_position("-0001", 17) == -1 &&
                       config::ltx2::resolve_frame_position("+8", 17) == 8 &&
                       config::ltx2::resolve_frame_position("-9223372036854775808", 17) ==
                           std::numeric_limits<std::int64_t>::min(),
                   "names in any case and around spaces; integers with leading zeros");
    const std::vector<config::ltx2::ImageCondition> named = {
        record("first.png", "first"), record("last.png", "last"), record("mid.png", "8")};
    KINOMTL_EXPECT(resolve_frame_positions(named, 17) == std::vector<std::int64_t>({0, 16, 8}),
                   "every record's frame, in author order");
    KINOMTL_EXPECT(
        position_refusal({"last"}, 0) == "a frame position resolves against at least one frame" &&
            position_refusal({"17"}, 17) == "image frame_index 17 is outside 17 frames" &&
            position_refusal({"40"}, 17) == "image frame_index 40 is outside 17 frames" &&
            position_refusal({"0040"}, 17) == "image frame_index 40 is outside 17 frames" &&
            position_refusal({"99999999999999999999999"}, 17) ==
                "image frame_index 99999999999999999999999 is outside 17 frames",
        "a frame at or past the last refused, however large");
    KINOMTL_EXPECT(position_refusal({"last", "16"}, 17) ==
                           "image frame_index 16 is conditioned more than once: last and 16 both "
                           "name frame 16" &&
                       position_refusal({"last", "last"}, 17) ==
                           "image frame_index 16 is conditioned more than once" &&
                       position_refusal({"first", "0"}, 17) ==
                           "image frame_index 0 is conditioned more than once: first and 0 both "
                           "name frame 0" &&
                       position_refusal({"LAST", " last"}, 17) ==
                           "image frame_index 16 is conditioned more than once" &&
                       position_refusal({"last", "it's"}, 17) ==
                           "a frame position takes first, last or a signed frame number, not it's",
                   "one frame conditioned twice, both spellings named when they differ");
    KINOMTL_EXPECT(position_refusal({"first", "last"}, 1) ==
                       "image frame_index 0 is conditioned more than once: first and last both "
                       "name frame 0",
                   "first and last on a one-frame run are one frame");
}

void check_options() {
    KINOMTL_EXPECT(config::ltx2::bind_options(cli::compose_generate({})).first_frame_mode ==
                           config::ltx2::FirstFrameMode::anchor &&
                       config::ltx2::bind_options(cli::compose_generate({})).images.empty(),
                   "anchor by default, no images");
    const config::ltx2::GenerateOptions guide = config::ltx2::bind_options(cli::compose_generate(
        std::vector<std::string_view>{"--first-frame-mode", "guide", "--image", "last.png@16"}));
    KINOMTL_EXPECT(
        guide.first_frame_mode == config::ltx2::FirstFrameMode::guide && guide.images.size() == 1,
        "guide, admitted without a frame-0 condition");
    KINOMTL_EXPECT(contains(refusal({"--first-frame-mode", "hold"}), "--first-frame-mode") &&
                       first_frame_mode_name(config::ltx2::FirstFrameMode::anchor) == "anchor" &&
                       first_frame_mode_name(config::ltx2::FirstFrameMode::guide) == "guide",
                   "an unknown mode refused by its flag; the modes' names");
    const auto selected = [](std::vector<std::string_view> arguments) {
        return media_conditioning_selected(
            config::ltx2::bind_options(cli::compose_generate(arguments)));
    };
    const auto refused = [&](std::vector<std::string_view> arguments) {
        try {
            selected(std::move(arguments));
        } catch (const Error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    KINOMTL_EXPECT(
        !selected({}) && !selected({"--save-all-sidecars"}) &&
            selected({"--save-all-sidecars", "--image", "a.png"}) &&
            !selected(
                {"--save-all-sidecars", "--no-save-media-conditioning", "--image", "a.png"}) &&
            selected({"--save-media-conditioning", "--image", "a.png"}) &&
            !selected({"--image", "a.png"}) &&
            selected({"--save-all-sidecars", "--hdr", "ACESCCT", "--hdr-reference", "clip.mp4"}) &&
            selected({"--save-media-conditioning", "--reference-video", "guide.mov"}) &&
            !selected({"--save-all-sidecars", "--reference-video", "guide.mov",
                       "--reference-video-strength", "0"}),
        "the media sidecars: asked for, or under save-all with images or a reference");
    KINOMTL_EXPECT(refused({"--save-media-conditioning"}) ==
                       "--save-media-conditioning requires --image, --hdr-reference, or "
                       "--reference-video active in a denoising stage",
                   "asked for without an image or a reference, refused");
}

void check_plan_lines() {
    const std::vector<config::ltx2::ImageCondition> records =
        images({"--image", "first.png", "--image", "last.png@LAST:0.9:0.5", "--image",
                "mid.png@008:0.25"});
    KINOMTL_EXPECT(describe_image(records[0], 17) == "first.png; frame=first (0); strength=1" &&
                       describe_image(records[1], 17) ==
                           "last.png; frame=LAST (16); strength=0.9 (stage 1) / 0.5 (stage 2)" &&
                       describe_image(records[2], 17) == "mid.png; frame=008; strength=0.25",
                   "the plan lines: a name with its frame, an integer as typed, one strength or "
                   "each stage's");
}

}  // namespace

int main() {
    return test::run("image_conditions", [] {
        check_shorthand();
        check_shorthand_refusals();
        check_member_flags();
        check_chunk_members();
        check_positions();
        check_options();
        check_plan_lines();
    });
}
