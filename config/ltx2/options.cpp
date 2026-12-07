#include "config/ltx2/options.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <system_error>

#include "config/generate_config.hpp"
#include "config/ltx2/adain.hpp"
#include "config/ltx2/duration.hpp"
#include "config/ltx2/stage_adapters.hpp"
#include "config/output_paths.hpp"
#include "config/user_paths.hpp"
#include "kinomtl/frame_rate.hpp"
#include "kinomtl/ltx2/hdr_recipe.hpp"
#include "kinomtl/ltx2/model_files.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/recipe.hpp"
#include "kinomtl/sampling.hpp"
#include "kinomtl/text/numbers.hpp"
#include "kinomtl/text/strings.hpp"

namespace kinomtl::config::ltx2 {

namespace {

constexpr Require require;

// Whether the adapter at `named` is the IC-LoRA file the model files found at `found`: that file,
// or one by its name, which is how they find it.
bool is_found_file(const std::filesystem::path& named, const std::filesystem::path& found) {
    std::error_code error;
    return named.filename() == found.filename() || std::filesystem::equivalent(named, found, error);
}

// Whether `given` differs from `file` by more than 0.1% of `file`, exactly: |g - f| > f / 1000,
// which over whole numbers is |gn fd - fn gd| > gd fn / 1000, rounded down.
bool beyond_tenth_percent(FrameRate given, FrameRate file) {
    const __int128 difference = static_cast<__int128>(given.numerator) * file.denominator -
                                static_cast<__int128>(file.numerator) * given.denominator;
    return (difference < 0 ? -difference : difference) >
           static_cast<__int128>(given.denominator) * file.numerator / 1000;
}

// A rate as a message shows it: whole, or to three decimals, 29.97 for 30000/1001.
std::string rate_text(FrameRate rate) {
    if (rate.denominator == 1) {
        return std::to_string(rate.numerator);
    }
    const double fps = static_cast<double>(rate.numerator) / static_cast<double>(rate.denominator);
    return text::shortest(std::round(fps * 1000.0) / 1000.0);
}

}  // namespace

Sampler resolve_sampler(StageSampler sampler, kinomtl::ltx2::ModelGeneration generation) noexcept {
    switch (sampler) {
        case StageSampler::deterministic:
            return Sampler::euler;
        case StageSampler::ancestral:
            return Sampler::ancestral;
        case StageSampler::automatic:
            break;
    }
    return generation == kinomtl::ltx2::ModelGeneration::ltx25 ? Sampler::ancestral
                                                               : Sampler::euler;
}

std::optional<Sampler> stage_sampler(const GenerateOptions& options, int stage,
                                     kinomtl::ltx2::ModelGeneration generation) {
    const StageSampler choice = stage == 1 ? options.stage1_sampler : options.stage2_sampler;
    if (choice != StageSampler::automatic) {
        return resolve_sampler(choice, generation);
    }
    if (const std::optional<Sampler>& recipe =
            stage == 1 ? options.stage1_recipe_sampler : options.stage2_recipe_sampler) {
        return recipe;
    }
    if (options.hdr && options.hdr_reference) {
        return Sampler::euler;
    }
    return std::nullopt;
}

std::string_view sampler_name(Sampler sampler) noexcept {
    return sampler == Sampler::ancestral ? "ancestral" : "deterministic";
}

void VaeTiling::apply(kinomtl::ltx2::VideoDecodeOptions& options) const {
    const std::string chosen = mode                            ? *mode
                               : tile_frames || overlap_frames ? std::string("custom")
                                                               : std::string("auto");
    if (chosen != "custom") {
        require(!tile_frames,
                "--vae-temporal-tile-frames needs --vae-tiling custom, not " + chosen);
        options.tile_frames =
            chosen == "single" ? std::optional<std::int64_t>(0) : std::optional<std::int64_t>();
        return;
    }
    const std::int64_t tile = tile_frames.value_or(256);
    const std::int64_t overlap = overlap_frames.value_or(24);
    require(tile == 0 || (tile >= 16 && tile % 8 == 0),
            "--vae-temporal-tile-frames must be 0 or a multiple of 8 that is at least 16, not " +
                std::to_string(tile));
    require(overlap % 8 == 0 && (tile == 0 || overlap < tile),
            "--vae-temporal-overlap-frames must be a multiple of 8 smaller than the temporal "
            "tile, not " +
                std::to_string(overlap));
    options.tile_frames = tile;
    options.overlap_frames = overlap;
}

FrameRate parse_frame_rate(std::string_view option, std::string_view text) {
    const std::string message = std::string(option) +
                                " takes a frame rate greater than 0, such as 24, 23.976 or "
                                "24000/1001, not " +
                                std::string(text);
    FrameRate rate;
    const std::size_t slash = text.find('/');
    if (slash != std::string_view::npos) {
        const auto read = [&](std::string_view part) {
            std::int64_t value = 0;
            const auto [end, error] =
                std::from_chars(part.data(), std::to_address(part.end()), value);
            require(error == std::errc() && end == std::to_address(part.end()) && value > 0,
                    message);
            return value;
        };
        rate.numerator = read(text.substr(0, slash));
        rate.denominator = read(text.substr(slash + 1));
    } else {
        const std::size_t point = text.find('.');
        const std::string_view whole = text.substr(0, point);
        const std::string_view fraction =
            point == std::string_view::npos ? std::string_view() : text.substr(point + 1);
        const auto digits = [](std::string_view part) {
            return part.find_first_not_of("0123456789") == std::string_view::npos;
        };
        require(!(whole.empty() && fraction.empty()) && digits(whole) && digits(fraction) &&
                    whole.size() + fraction.size() <= 18,
                message);
        rate.numerator = 0;
        for (const char c : std::string(whole) + std::string(fraction)) {
            rate.numerator = rate.numerator * 10 + (c - '0');
        }
        rate.denominator = 1;
        for (std::size_t i = 0; i < fraction.size(); ++i) {
            rate.denominator *= 10;
        }
        require(rate.numerator > 0, message);
    }
    const std::int64_t divisor = std::gcd(rate.numerator, rate.denominator);
    rate.numerator /= divisor;
    rate.denominator /= divisor;
    return rate;
}

void check_two_stage_size(std::int64_t width, std::int64_t height) {
    constexpr auto multiple = 2 * kinomtl::ltx2::kVideoSpaceScale;
    if (width % multiple != 0 || height % multiple != 0) {
        throw ConfigError(
            "a two-stage run needs width and height to be multiples of 64 because "
            "stage 1 runs at half size (got " +
            std::to_string(width) + " x " + std::to_string(height) + ")");
    }
}

void resolve_stages(GenerateOptions& options, kinomtl::ltx2::ModelGeneration generation) {
    // A frozen video is one stage at its video's size.
    if (options.frozen_video && options.stages.value_or(1) != 1) {
        throw ConfigError(
            "stages: a run of a frozen video is one stage at the video's size, which holds it as "
            "it is; leave stages out");
    }
    // Text to audio is one stage.
    const std::int64_t stages = options.stages.value_or(
        !options.generate_video || options.frozen_video
            ? 1
            : kinomtl::ltx2::default_stages(
                  generation, options.hdr.has_value() && options.hdr_reference.has_value()));
    if (stages == 1 && options.stop_after_stage1) {
        throw ConfigError(
            "stages 1 runs stage 1 alone at the output size, and stop_after stage-1 makes a draft "
            "of it at half size: a run is one or the other");
    }
    if (stages == 1 && !options.adain.given.empty()) {
        throw adain_refusal(options.adain.given, "this run's one stage has no upscale",
                            "give stages 2");
    }
    if (stages == 1 && (options.coherence.stage2.strength != 0.0 ||
                        !options.coherence.stage2.sigma_window.empty())) {
        throw ConfigError(
            "refiner_coherence takes the refine's steps, and this run's one stage has no refine: "
            "leave refiner_coherence out, or give stages 2");
    }
    if (stages == 2) {
        check_two_stage_size(options.width, options.height);
    }
    options.stages = stages;
}

void resolve_frozen_video(GenerateOptions& options, const kinomtl::VideoFileInfo& file) {
    if (!options.frozen_video) {
        return;
    }
    const FrozenVideoChoice& frozen = *options.frozen_video;
    const std::string held = "frozen_video " + frozen.path.string();
    if (options.auto_duration) {
        throw ConfigError("auto_duration predicts a run's frames, and " + held +
                          " has its own: leave auto_duration out, or give frames or a duration");
    }
    if (file.frames < 9) {
        throw ConfigError(held + " holds " + std::to_string(file.frames) +
                          " frames, fewer than the 9 a run of it takes");
    }
    // The MP4 passes the file's frames through with their own times, so a rate given that is not
    // the file's would put the frames the run holds and the sound it makes on another clock than
    // the picture's; within 0.1% it is the file's, such as 29.97 for 30000/1001. The run's clock is
    // then the file's exact rate either way: a duration's frames, the sound and the rate the run
    // records, which a rate given a little off would round to other frames than the file's.
    if (frozen.fps_given && beyond_tenth_percent(options.fps, file.rate)) {
        throw ConfigError("fps " + rate_text(options.fps) +
                          (frozen.fps_source.empty() ? "" : ", set by " + frozen.fps_source) +
                          ", is not " + held + "'s rate, " + rate_text(file.rate) +
                          ", whose frame times its MP4 keeps: leave fps out to take the file's");
    }
    const FrameRate rate = file.rate;
    const std::int64_t frames = !frozen.frames_given ? (file.frames - 1) / 8 * 8 + 1
                                : frozen.duration    ? covering_frames(*frozen.duration, rate)
                                                     : options.frames;
    if (frames > file.frames) {
        throw ConfigError((frozen.duration ? "duration: " + std::to_string(frames) +
                                                 " frames cover it at the run's rate"
                                           : "frames: " + std::to_string(frames)) +
                          ", and " + held + " holds " + std::to_string(file.frames));
    }
    options.fps = rate;
    options.frames = frames;
}

double frozen_audio_seconds(const GenerateOptions& options) {
    return static_cast<double>(options.frames) * static_cast<double>(options.fps.denominator) /
               static_cast<double>(options.fps.numerator) +
           1.0;
}

void resolve_frozen_audio(GenerateOptions& options, const kinomtl::AudioFileInfo& file) {
    if (!options.frozen_audio) {
        return;
    }
    FrozenAudioChoice frozen = *options.frozen_audio;
    const std::string held = "frozen_audio " + frozen.path.string();
    if (options.auto_duration) {
        throw ConfigError("auto_duration predicts a run's frames, and " + held +
                          " sets them: leave auto_duration out, or give frames or a duration");
    }
    if (options.frozen_video) {
        throw ConfigError(held +
                          " holds a sound while the run generates its video, and frozen_video "
                          "holds a video while the run generates its sound: give one of them");
    }
    if (!options.generate_video || !options.generate_audio) {
        throw ConfigError(held +
                          " is held beside the video the run generates to it: leave "
                          "generate_video and generate_audio on");
    }
    if (options.chunks) {
        throw ConfigError(held + " is held whole beside the clip: leave the chunk options out");
    }
    if (options.hdr || options.hdr_reference) {
        throw ConfigError(held + " is held beside an SDR video: leave hdr out");
    }
    if (options.refiner.audio && *options.refiner.audio != kinomtl::ltx2::RefinerAudio::frozen) {
        throw ConfigError("refiner_audio " +
                          std::string(kinomtl::ltx2::refiner_audio_name(*options.refiner.audio)) +
                          ": " + held + " is held in stage 2 too; leave refiner_audio out");
    }
    // The frames whose time the sound covers at the run's rate, F / fps <= frames / rate, then
    // 8k + 1 of them. The arithmetic is 128-bit: an exact rate's terms reach 18 digits as a long
    // decimal such as 29.97002997002997 gives them, and 63 bits as a fraction, and every value here
    // stays below 2^127.
    const FrameRate& fps = options.fps;
    const auto rate = static_cast<__int128>(file.sample_rate);
    const __int128 covered =
        file.frames * static_cast<__int128>(fps.numerator) / (rate * fps.denominator);
    const __int128 grid = covered >= 1 ? (covered - 1) / 8 * 8 + 1 : 0;
    const std::string lasts = held + " lasts " +
                              text::shortest(static_cast<double>(file.frames) / file.sample_rate) +
                              " s, " + text::decimal(grid) + " frames at the run's rate";
    if (grid < 9) {
        throw ConfigError(lasts + ", fewer than the 9 a run takes");
    }
    const std::int64_t frames =
        frozen.frames_given
            ? options.frames
            : static_cast<std::int64_t>(std::min(static_cast<__int128>(options.frames), grid));
    if (frames > grid) {
        throw ConfigError("frames: " + std::to_string(frames) + ", and " + lasts);
    }
    // The frames' time at the file's rate, rounded: F * rate / fps.
    const __int128 span = frames * rate * fps.denominator;
    const auto numerator = static_cast<__int128>(fps.numerator);
    frozen.samples = static_cast<std::int64_t>((2 * span + numerator) / (2 * numerator));
    frozen.sample_rate = file.sample_rate;
    frozen.channels = file.channels;
    options.frames = frames;
    options.refiner.audio = kinomtl::ltx2::RefinerAudio::frozen;
    options.frozen_audio = frozen;
}

std::optional<kinomtl::ltx2::HdrConversion> resolve_conversion(
    GenerateOptions& options, const kinomtl::ltx2::ModelFiles& files,
    std::vector<std::string>& warnings) {
    const kinomtl::ltx2::ModelGeneration generation = files.generation;
    if (!options.hdr ||
        (!options.hdr_reference && generation != kinomtl::ltx2::ModelGeneration::ltx23)) {
        return std::nullopt;
    }
    // Text: a text station, the unconditional prompt, or a prompt that holds
    // more than whitespace, which the configuration has stripped.
    const PromptSource& prompt = options.prompt;
    const bool prompted =
        prompt.unconditional || !prompt.file.empty() || (prompt.text && !prompt.text->empty());
    kinomtl::ltx2::HdrConversion conversion = kinomtl::ltx2::resolve_hdr_conversion(
        {.generation = generation,
         .adapters = options.adapters,
         .reference = options.hdr_reference.has_value(),
         .stages = static_cast<int>(options.stages.value_or(2)),
         .audio = options.generate_audio,
         .generated_keyframes = options.generated_keyframes,
         .images = !options.images.empty(),
         .text_given = prompted || !options.text_conditioning.empty(),
         .found = files.hdr_adapter});
    if (conversion.found) {
        kinomtl::ltx2::AdapterSelection selection;
        selection.path = conversion.adapter_path;
        options.adapters.push_back(std::move(selection));
        options.found_hdr_adapter = options.adapters.size() - 1;
    }
    if (!conversion.scene_embedding.empty()) {
        options.text_conditioning = conversion.scene_embedding;
    } else if (prompted && options.text_conditioning.empty() && !options.restart) {
        warnings.emplace_back(
            "The prompt replaces the HDR IC-LoRA's scene embedding; the adapter was trained with "
            "one fixed caption, so a prompt conditions it outside that training");
    }
    // Every one of Lightricks' LTX-2.5 IC-LoRAs declares reference_downscale_factor, Deblur,
    // Decompression and Ingredients alike, so a named one is taken over the SDR-to-HDR file found:
    // in every run that denoises with it, a stage-2 restart's included; a decode restart does not.
    const bool denoises = denoises_stage(options, 1) || denoises_stage(options, 2);
    if (generation == kinomtl::ltx2::ModelGeneration::ltx25 && !conversion.found &&
        !files.hdr_adapter.empty() && denoises &&
        !is_found_file(conversion.adapter_path, files.hdr_adapter)) {
        warnings.push_back("Adapter " + text::display_bytes(conversion.adapter_path.string()) +
                           " declares reference_downscale_factor, as each of Lightricks' LTX-2.5 "
                           "IC-LoRAs does, so this conversion takes it as its HDR IC-LoRA in place "
                           "of the SDR-to-HDR file the run found, " +
                           text::display_bytes(files.hdr_adapter.string()) +
                           "; leave the adapter out to convert with that file");
    }
    return conversion;
}

bool uses_reference_video(const GenerateOptions& options, int stage) {
    const auto& reference = options.reference_video;
    return reference && reference->strength > 0.0 &&
           (reference->stage == 0 || reference->stage == stage) && options.generate_video &&
           !options.frozen_video && !(options.restart && options.restart->stage == "audio") &&
           denoises_stage(options, stage);
}

bool media_conditioning_selected(const GenerateOptions& options) {
    const bool media = !options.images.empty() || options.hdr_reference.has_value() ||
                       uses_reference_video(options, 1) || uses_reference_video(options, 2);
    if (options.save_media_conditioning.value == true && !media) {
        throw Error(
            "--save-media-conditioning requires --image, --hdr-reference, or "
            "--reference-video active in a denoising stage");
    }
    return options.save_media_conditioning.selected(options.save_all_sidecars && media);
}

std::filesystem::path output_directory(const GenerateOptions& options) {
    return options.output_dir.empty() ? std::filesystem::path("outputs") : options.output_dir;
}

std::vector<GenerateOptions> seed_runs(const GenerateOptions& options) {
    if (options.seeds.empty()) {
        return {options};
    }
    std::vector<GenerateOptions> runs;
    for (const std::uint64_t seed : options.seeds) {
        if (!options.output.empty() && std::ranges::count(options.seeds, seed) > 1) {
            throw ConfigError("output names one video for each seed, and seed " +
                              std::to_string(seed) + " is listed twice");
        }
        GenerateOptions run = options;
        run.seed = seed;
        run.seeds.clear();
        const std::string token = "_s" + std::to_string(seed);
        if (!run.output.empty()) {
            const std::filesystem::path video = normalized_video_path(expand_user(run.output));
            run.output =
                video.parent_path() / (video.stem().string() + token + video.extension().string());
        } else if (!run.output_prefix.empty()) {
            run.output_prefix += token;
        }
        runs.push_back(std::move(run));
    }
    return runs;
}

std::string default_output_prefix(kinomtl::ltx2::ModelGeneration generation, std::int64_t width,
                                  std::int64_t height, std::int64_t frames, std::uint64_t seed) {
    std::string name = "ltx" + std::string(generation_name(generation));
    std::erase(name, '.');
    return name + "_" + std::to_string(width) + "x" + std::to_string(height) + "x" +
           std::to_string(frames) + "_s" + std::to_string(seed);
}

std::string default_audio_prefix(kinomtl::ltx2::ModelGeneration generation, std::int64_t frames,
                                 std::uint64_t seed) {
    std::string name = "ltx" + std::string(generation_name(generation));
    std::erase(name, '.');
    return name + "_audio_" + std::to_string(frames) + "_s" + std::to_string(seed);
}

}  // namespace kinomtl::config::ltx2
