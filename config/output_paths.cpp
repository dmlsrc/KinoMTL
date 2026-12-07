#include "config/output_paths.hpp"

#include <CoreFoundation/CFCharacterSet.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <system_error>
#include <utility>

#include "config/user_paths.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/unicode.hpp"

namespace kinomtl::config {

namespace {

constexpr const char* kFallbackPrefix = "kinomtl";

// Whether a character is a letter or a number: Unicode's general categories L and N. Core
// Foundation's alphanumeric set is L, M and N, its non-base set M.
bool letter_or_number(char32_t point) {
    if (point < 0x80) {
        return (point >= '0' && point <= '9') || (point >= 'A' && point <= 'Z') ||
               (point >= 'a' && point <= 'z');
    }
    static const CFCharacterSetRef alphanumeric =
        CFCharacterSetGetPredefined(kCFCharacterSetAlphaNumeric);
    static const CFCharacterSetRef marks = CFCharacterSetGetPredefined(kCFCharacterSetNonBase);
    return CFCharacterSetIsLongCharacterMember(alphanumeric, point) &&
           !CFCharacterSetIsLongCharacterMember(marks, point);
}

// The name for a prefix. Whitespace becomes '_' and leaves the ends with '.' and '_', so stripping
// it from both ends first changes nothing.
std::string output_name(std::string_view prefix) {
    std::string name;
    for (std::size_t at = 0; at < prefix.size();) {
        const std::size_t start = at;
        const std::optional<char32_t> point = text::next_code_point(prefix, at);
        if (point &&
            (letter_or_number(*point) || *point == '-' || *point == '_' || *point == '.')) {
            name.append(prefix.substr(start, at - start));
        } else {
            name.push_back('_');
        }
    }
    const std::size_t first = name.find_first_not_of("._");
    if (first == std::string::npos) {
        return kFallbackPrefix;
    }
    return name.substr(first, name.find_last_not_of("._") - first + 1);
}

// Whether something is at `path`, a symbolic link included, broken or not.
bool occupied(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::exists(std::filesystem::symlink_status(path, error));
}

// Every run gets a fresh bundle, even when it selects only some of the sidecars. Return the
// conflicting path so an exact output can name what prevents it from taking this stem.
std::filesystem::path conflict(const OutputBundle& bundle, const OutputRequest& request) {
    for (const std::filesystem::path* path :
         {&bundle.video, &bundle.audio, &bundle.stage1_latents, &bundle.final_latents,
          &bundle.stage2_upscaled, &bundle.stage2_start, &bundle.text_conditioning,
          &bundle.stage1_conditioning, &bundle.stage2_conditioning, &bundle.run_log,
          &bundle.console_log, &bundle.effective_config, &bundle.audio_waveform,
          &bundle.original_video, &bundle.vae_frames, &bundle.frames, &bundle.exr_frames,
          &bundle.heic_frames, &bundle.intermediates}) {
        if ((path == &bundle.intermediates && !request.intermediates) ||
            (path == &bundle.vae_frames && !request.vae_frames) ||
            (path == &bundle.frames && !request.frames) ||
            (path == &bundle.exr_frames && !request.exr_frames) ||
            (path == &bundle.heic_frames && !request.heic_frames)) {
            continue;
        }
        if (occupied(*path)) {
            return *path;
        }
        const std::filesystem::path marker = reservation_marker(*path);
        if (occupied(marker)) {
            return marker;
        }
    }
    return {};
}

void make_parent(const std::filesystem::path& file) {
    const std::filesystem::path parent = file.parent_path();
    std::error_code error;
    if (!parent.empty() && !std::filesystem::create_directories(parent, error) && error) {
        throw Error("cannot make the output directory " + parent.string() + ": " + error.message());
    }
}

}  // namespace

std::filesystem::path timestamped_output_base(const std::filesystem::path& directory,
                                              std::string_view prefix, std::time_t now) {
    std::tm local{};
    localtime_r(&now, &local);
    char stamp[32];
    std::strftime(stamp, sizeof stamp, "%Y%m%d_%H%M%S", &local);
    return expand_user(directory) / (output_name(prefix) + "_" + stamp);
}

std::filesystem::path normalized_video_path(const std::filesystem::path& path) {
    if (!path.has_filename() || path.filename() == "." || path.filename() == "..") {
        throw Error("the output " + path.string() + " names no file");
    }
    if (text::ascii_lower(path.extension().string()) == ".mp4") {
        return path;
    }
    std::filesystem::path video = path;
    return video.replace_extension(".mp4");
}

OutputBundle output_bundle(const std::filesystem::path& video) {
    OutputBundle bundle;
    bundle.video = normalized_video_path(video);
    const std::filesystem::path parent = bundle.video.parent_path();
    const std::string stem = bundle.video.stem().string();
    const auto beside = [&](const char* suffix) { return parent / (stem + suffix); };
    bundle.audio = beside(".m4a");
    bundle.stage1_latents = beside("_stage1.safetensors");
    bundle.final_latents = beside(".safetensors");
    bundle.stage2_upscaled = beside("_stage2_upscaled.safetensors");
    bundle.stage2_start = beside("_stage2_start.safetensors");
    bundle.text_conditioning = beside("_text.safetensors");
    bundle.stage1_conditioning = beside("_stage1_conditioning.safetensors");
    bundle.stage2_conditioning = beside("_stage2_conditioning.safetensors");
    bundle.run_log = beside("_run.json");
    bundle.console_log = beside("_console.log");
    bundle.effective_config = beside("_config.toml");
    bundle.audio_waveform = beside(".wav");
    bundle.original_video = beside("_orig.mp4");
    bundle.vae_frames = beside("_vae_frames");
    bundle.intermediates = beside("_intermediates");
    bundle.frames = beside("_frames.safetensors");
    bundle.exr_frames = beside("_exr");
    bundle.heic_frames = beside("_heic");
    return bundle;
}

std::filesystem::path reservation_marker(const std::filesystem::path& target) {
    return target.parent_path() / (target.filename().string() + ".kinomtl-reservation");
}

namespace {

// The marker for `target`, made; empty when it exists already.
std::filesystem::path make_marker(const std::filesystem::path& target) {
    const std::filesystem::path marker = reservation_marker(target);
    const int file = ::open(marker.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (file < 0) {
        const int error = errno;
        if (error == EEXIST) {
            return {};
        }
        throw Error("cannot reserve " + target.string() + ": " + std::strerror(error));
    }
    const std::string text =
        "pid=" + std::to_string(getpid()) + "\ntarget=" + target.filename().string() + "\n";
    const bool written = ::fchmod(file, 0600) == 0 && ::write(file, text.data(), text.size()) ==
                                                          static_cast<ssize_t>(text.size());
    const int error = errno;
    ::close(file);
    if (!written) {
        ::unlink(marker.c_str());
        throw Error("cannot reserve " + target.string() + ": " + std::strerror(error));
    }
    return marker;
}

}  // namespace

OutputReservation::OutputReservation(const std::filesystem::path& target, Leftovers* leftovers)
    : marker_(make_marker(target)) {
    if (!marker_.empty()) {
        leftover_ = Leftover(leftovers, marker_, Leftovers::Kind::file);
    }
    if (marker_.empty()) {
        throw Error(target.string() + " is already reserved by " +
                    reservation_marker(target).string() +
                    "; another run may still own it. If no run is active, remove that marker "
                    "and retry");
    }
}

std::optional<OutputReservation> OutputReservation::try_reserve(const std::filesystem::path& target,
                                                                Leftovers* leftovers) {
    std::filesystem::path marker = make_marker(target);
    if (marker.empty()) {
        return std::nullopt;
    }
    return OutputReservation(std::move(marker), leftovers, Adopt{});
}

OutputReservation::OutputReservation(OutputReservation&& other) noexcept
    : marker_(std::exchange(other.marker_, {})), leftover_(std::move(other.leftover_)) {}

OutputReservation& OutputReservation::operator=(OutputReservation&& other) noexcept {
    if (this != &other) {
        release();
        marker_ = std::exchange(other.marker_, {});
        leftover_ = std::move(other.leftover_);
    }
    return *this;
}

OutputReservation::~OutputReservation() { release(); }

void OutputReservation::release() noexcept {
    if (!marker_.empty()) {
        ::unlink(marker_.c_str());
        marker_.clear();
        leftover_ = Leftover();
    }
}

ReservedOutput reserve_output(const OutputRequest& request, std::time_t now, Leftovers* leftovers) {
    const bool generated = request.output.empty();
    std::filesystem::path video;
    if (generated) {
        const std::string prefix = request.prefix.empty() ? request.default_prefix : request.prefix;
        video = timestamped_output_base(
            request.directory, request.suffix.empty() ? prefix : prefix + "_" + request.suffix,
            now);
        video += ".mp4";
    } else {
        video = normalized_video_path(expand_user(request.output));
    }
    make_parent(video);
    for (int collision = 1;; ++collision) {
        OutputBundle bundle = output_bundle(
            collision == 1 ? video
                           : video.parent_path() / (video.stem().string() + "_" +
                                                    std::to_string(collision) + ".mp4"));
        const std::filesystem::path taken = conflict(bundle, request);
        if (taken.empty()) {
            // The exclusive create settles two runs reaching the same free name together.
            const std::filesystem::path& media = request.audio_only ? bundle.audio : bundle.video;
            std::optional<OutputReservation> reservation =
                generated ? OutputReservation::try_reserve(media, leftovers)
                          : std::optional{OutputReservation(media, leftovers)};
            if (reservation) {
                return {std::move(bundle), std::move(*reservation)};
            }
        }
        if (!generated) {
            throw Error("--output conflicts with " + taken.string() +
                        "; choose another output stem or, if no run owns it, remove that path");
        }
    }
}

}  // namespace kinomtl::config
