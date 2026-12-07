// LTX-2's image conditions as a request states them: the ordered --image records, the shorthand
// that starts each, the member flags that set one member of the latest, frame positions resolved
// against the run's frames, and each stage's strength.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "config/admission.hpp"
#include "config/field.hpp"
#include "config/model.hpp"
#include "kinomtl/text/value.hpp"

namespace kinomtl::config::ltx2 {

// One image condition.
struct ImageCondition {
    std::filesystem::path path;
    std::string frame_index = "first";  // first, last, or a signed frame number as written
    double strength = 1.0;
    std::optional<double> stage1_strength;
    std::optional<double> stage2_strength;
    bool each_chunk = false;
    std::vector<double> attention_bias = {};

    // The strength stage 1 or 2 applies: its own when set, else the common one.
    double strength_for_stage(int stage) const;
};

// What a clip-time condition on frame 0 does. Anchor holds the image at latent frame 0.
// Guide appends its tokens. Every other placement appends tokens either way.
enum class FirstFrameMode { anchor, guide };
std::string_view first_frame_mode_name(FirstFrameMode mode) noexcept;
// "anchor" or "guide"; throws kinomtl::Error naming `option` for anything else.
FirstFrameMode parse_first_frame_mode(std::string_view option, std::string_view text);

// The image records of a command line: --image starts one from its shorthand, and each member flag
// sets one member of the latest. Throws kinomtl::Error, its message prefixed with the flag, for a
// member flag before any --image, a member set twice, and a value the member does not take.
class ImageConditions {
   public:
    static bool member_flag(std::string_view option) noexcept;

    // --image TEXT: PATH[@POSITION][:STRENGTH] or PATH[@POSITION]:STAGE1:STAGE2, read without
    // touching the file system. From the right, every :suffix that reads as a number, trimmed of
    // ASCII's spaces, as std::from_chars reads it, is a number, up to two. Then a last @suffix
    // that is first, last or a signed frame number is the position. The rest is the path.
    // One number is the strength of both stages, two the stages' own, each from 0 to 1.
    void start(std::string_view text);
    void set_member(std::string_view option, std::string_view value);

    const std::vector<ImageCondition>& records() const noexcept { return records_; }
    // Each record's members as given, path first.
    const std::vector<std::vector<std::string>>& assigned() const noexcept { return assigned_; }

   private:
    std::vector<ImageCondition> records_;
    std::vector<std::vector<std::string>> assigned_;  // each record's members set so far
};

// A frame position takes first, last, or a signed frame number, trimmed of ASCII spaces.
// Throws kinomtl::Error otherwise.
void check_frame_position(std::string_view spec);
// The frame a position names where no frame count is known, as a key two positions share when
// they name one frame. First and signed zero map to 0, integers drop padding, and last stays last.
std::string frame_position_key(std::string_view spec);
// The pixel frame `spec` names in a run of `frames` frames: first is 0, last frames - 1, an
// integer itself. Throws kinomtl::Error for an integer at or past `frames`.
std::int64_t resolve_frame_position(std::string_view spec, std::int64_t frames);
// Every record's frame, in author order. Local last returns a placeholder of 0 and the engine
// resolves it against each chunk. Throws kinomtl::Error for two clip-time images on one output
// frame.
std::vector<std::int64_t> resolve_frame_positions(std::span<const ImageCondition> images,
                                                  std::int64_t frames);
// Throws kinomtl::Error for two conditions on `frame`, a frame number or a frame_position_key,
// written as `earlier` and `later`: "image frame_index FRAME is conditioned more than once", and,
// when the two are written differently, which two name it.
[[noreturn]] void refuse_repeated_frame(std::string_view frame, std::string_view earlier,
                                        std::string_view later);

// The plan line for one record: the path, the position as written with the frame a name resolves
// to, and one strength or each stage's.
std::string describe_image(const ImageCondition& image, std::int64_t frames);

// frame_index: a TOML integer or integral float spelled as its string, then the frame position
// grammar.
std::string frame_index_text(const Admission& a, const text::Value& value,
                             const std::string& where);

// LTX-2's record members (ModelConfiguration::admit_record_member): an image record's path, a
// nonempty string, its frame_index as above, strengths from 0 to 1, an optional each_chunk
// boolean, and an optional list of attention biases from -128 to 128.
void admit_record_member(const Admission& a, const GenerateField& field, std::string_view name,
                         const text::Value& member, const std::string& where);

// LTX-2's record collections' command line (ModelConfiguration::record_reader): the images, as
// --image and its member flags give them, a strength member's value read first, as the shorthand
// reads its numbers. Other record collections have their own reader.
std::unique_ptr<RecordReader> record_reader(const GenerateField& field);

}  // namespace kinomtl::config::ltx2
