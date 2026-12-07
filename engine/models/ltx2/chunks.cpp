#include "engine/models/ltx2/chunks.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include "engine/models/ltx2/latents.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/ltx2/generate.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/recipe.hpp"

namespace kinomtl::ltx2 {

std::string_view chunk_decode_name(ChunkDecode decode) noexcept {
    return decode == ChunkDecode::whole ? "whole" : "chunks";
}

std::string_view chunk_exposure_name(ChunkExposure exposure) noexcept {
    return exposure == ChunkExposure::off ? "off" : "keep";
}

namespace {

constexpr Require require("LTX chunks: ");

constexpr std::int64_t kTime = 8;  // pixel frames a latent frame spans after the first

bool on_grid(std::int64_t frames) { return frames >= 1 && (frames - 1) % kTime == 0; }

std::int64_t latents_of(std::int64_t frames) { return (frames - 1) / kTime + 1; }

void check_chunk_window(std::int64_t chunk_frames, std::int64_t carry_frames) {
    require(on_grid(chunk_frames),
            "a chunk's frames must be 8k + 1, not " + std::to_string(chunk_frames));
    require(on_grid(carry_frames) && latents_of(carry_frames) >= 3,
            "the carried frames must be 8k + 1 and at least 17, three latent frames, not " +
                std::to_string(carry_frames));
    require(carry_frames < chunk_frames, "the carried frames, " + std::to_string(carry_frames) +
                                             ", must be fewer than a chunk's " +
                                             std::to_string(chunk_frames));
}

}  // namespace

std::size_t clip_chunk_index(std::int64_t frame, std::int64_t chunk_frames,
                             std::int64_t carry_frames) {
    check_chunk_window(chunk_frames, carry_frames);
    return frame < chunk_frames ? 0
                                : 1 + static_cast<std::size_t>((frame - chunk_frames) /
                                                               (chunk_frames - carry_frames));
}

std::vector<ChunkLayout> plan_chunks(std::int64_t frames, std::int64_t chunk_frames,
                                     std::int64_t carry_frames, std::int64_t blend_frames) {
    require(on_grid(frames), "a clip's frames must be 8k + 1, not " + std::to_string(frames));
    const std::size_t last_index = clip_chunk_index(frames - 1, chunk_frames, carry_frames);
    require(blend_frames >= 0 && blend_frames <= carry_frames,
            "the blended frames must be from 0 to the carried " + std::to_string(carry_frames) +
                ", not " + std::to_string(blend_frames));
    const std::int64_t last_frames =
        frames - static_cast<std::int64_t>(last_index) * (chunk_frames - carry_frames);
    std::vector<ChunkLayout> chunks;
    chunks.reserve(last_index + 1);
    std::int64_t stitched = 0;  // the clip frames the chunks so far cover
    for (std::size_t i = 0; i <= last_index; ++i) {
        const bool last = i == last_index;
        const std::int64_t carried_in = i == 0 ? 0 : carry_frames;
        const ChunkLayout& chunk =
            chunks.emplace_back(ChunkLayout{.frames = last ? last_frames : chunk_frames,
                                            .start = stitched - carried_in,
                                            .carried_in = carried_in,
                                            .carried_out = last ? 0 : carry_frames,
                                            .blend_out = last ? 0 : blend_frames});
        // A seam blends fewer frames than the chunk before it owns, as ChunkLayout checks.
        require(chunk.blend_out < chunk.frames - chunk.carried_in,
                "a seam's blended frames, " + std::to_string(chunk.blend_out) +
                    ", must be fewer than the " + std::to_string(chunk.frames - chunk.carried_in) +
                    " frames chunk " + std::to_string(i) + " owns");
        stitched += chunk.frames - carried_in;
    }
    require(stitched == frames, "the chunks cover " + std::to_string(stitched) + " frames, not " +
                                    std::to_string(frames));
    return chunks;
}

std::optional<ChunkFrame> chunk_of_frame(std::span<const ChunkLayout> chunks, std::int64_t frame) {
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const ChunkLayout& chunk = chunks[i];
        if (frame >= chunk.owned_first() && frame < chunk.owned_end()) {
            return ChunkFrame{.chunk = i, .local = frame - chunk.start};
        }
    }
    return std::nullopt;
}

std::vector<ChunkAudio> plan_chunk_audio(std::span<const ChunkLayout> chunks, double fps) {
    std::vector<ChunkAudio> audio;
    for (const ChunkLayout& chunk : chunks) {
        ChunkAudio next{
            .frames = audio_latent_frames(chunk.frames, fps),
            .carried_in = chunk.carried_in == 0 ? 0 : audio_latent_frames(chunk.carried_in, fps)};
        if (!audio.empty()) {
            const ChunkAudio& previous = audio.back();
            require(next.carried_in <= previous.frames && next.carried_in < next.frames,
                    "a chunk's carried audio must fit in both chunks' audio");
            next.first = previous.first + previous.frames - next.carried_in;
        }
        audio.push_back(next);
    }
    return audio;
}

std::int64_t stitched_audio_frames(std::span<const ChunkAudio> audio) noexcept {
    return audio.empty() ? 0 : audio.back().first + audio.back().frames;
}

std::size_t chunk_prompts_taken(std::size_t given_prompts, std::size_t chunk_count) noexcept {
    return std::min(given_prompts, chunk_count - 1);
}

std::size_t chunk_prompts_taken(const GenerateRequest::Chunks& chunks, std::int64_t frames) {
    const std::vector<ChunkLayout> layout =
        plan_chunks(frames, chunks.frames, chunks.carry_frames, chunks.blend_frames);
    return chunk_prompts_taken(chunks.prompts.size(), layout.size());
}

std::optional<std::string> chunk_audio_slip_warning(std::span<const ChunkLayout> chunks,
                                                    std::span<const ChunkAudio> audio,
                                                    FrameRate rate) {
    require(audio.size() == chunks.size(), "each chunk's audio, one part per chunk");
    require(rate.numerator > 0 && rate.denominator > 0, "the frame rate must be positive");
    // A latent frame's samples: an audio advance of `latents` lasts latents * kLatentSamples /
    // kAudioSampleRate seconds, and a video advance of `frames` frames * den / num.
    constexpr std::int64_t kLatentSamples = kAudioHop * kAudioLatentScale;
    std::int64_t slipping = 0;
    std::int64_t video_advance = 0;
    std::int64_t audio_advance = 0;
    for (std::size_t k = 1; k < chunks.size(); ++k) {
        const std::int64_t video = chunks[k].start - chunks[k - 1].start;
        const std::int64_t latents = audio[k].first - audio[k - 1].first;
        // In 128 bits: a rate written as a long decimal's fraction has a large denominator.
        if (static_cast<__int128>(latents) * kLatentSamples * rate.numerator !=
            static_cast<__int128>(video) * kAudioSampleRate * rate.denominator) {
            if (slipping++ == 0) {
                video_advance = video;
                audio_advance = latents;
            }
        }
    }
    if (slipping == 0) {
        return std::nullopt;
    }
    const double fps = static_cast<double>(rate.numerator) / static_cast<double>(rate.denominator);
    const double per_second =
        static_cast<double>(kAudioSampleRate) / static_cast<double>(kLatentSamples);
    const double exact = static_cast<double>(video_advance) / fps * per_second;
    const double slip_ms = std::abs(exact - static_cast<double>(audio_advance)) / per_second * 1e3;
    const bool late = static_cast<double>(audio_advance) < exact;
    const auto seams = static_cast<std::int64_t>(chunks.size()) - 1;
    const std::string where = slipping < seams
                                  ? std::format("at {} of the {} seams", slipping, seams)
                              : seams == 1 ? std::string("at the seam")
                                           : std::format("at each of the {} seams", seams);
    std::string message = std::format(
        "the chunks' audio slips against their video {}: each chunk's window advances {} frames, "
        "{:.2f} audio latent frames at {:g} fps, and its audio {}, so where the chunks join the "
        "later chunk plays the sound it carries in {:.1f} ms {} than the earlier chunk did, and "
        "{:.1f} ms of it {}",
        where, video_advance, exact, fps, audio_advance, slip_ms, late ? "later" : "earlier",
        slip_ms, late ? "plays twice" : "is skipped");
    // The least video advance that lasts a whole number of audio latent frames, frames * den * 25
    // / num, and is a multiple of 8 frames, as a chunk's 8k + 1 frames less a carry's always are.
    using Wide = unsigned __int128;
    const auto gcd = [](Wide a, Wide b) {
        while (b != 0) {
            a = std::exchange(b, a % b);
        }
        return a;
    };
    const Wide numerator = static_cast<Wide>(rate.numerator);
    const Wide whole_frames =
        numerator / gcd(numerator, static_cast<Wide>(rate.denominator) *
                                       static_cast<Wide>(kAudioSampleRate / kLatentSamples));
    const Wide multiple = whole_frames / gcd(whole_frames, kTime) * kTime;
    if (multiple <= 240) {
        message += std::format(
            "; a chunk advance, its frames less the carried ones, of a multiple of {} frames "
            "keeps the audio on the video's time at {:g} fps",
            static_cast<std::int64_t>(multiple), fps);
    }
    return message;
}

}  // namespace kinomtl::ltx2
