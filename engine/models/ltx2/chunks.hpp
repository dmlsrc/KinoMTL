// A chunked run's plan, as the Lightricks reference lays one out (ltx-pipelines chunks/layout.py
// and operators.py): a clip generated as overlapping chunks, each of `chunk_frames` frames but the
// last, which may be shorter, every chunk but the last handing its last `carry_frames` frames to
// the next. The next chunk's window starts that many frames before the earlier one ends, and its
// first latent frames are the earlier chunk's last ones, held fixed. A chunk's latent frame f > 0
// spans the window's pixel frames 8f - 7 to 8f, so a window starting at clip frame s, a multiple of
// 8, spans the clip's latent frames s / 8 on: the chunks' latents, each taken after the latents it
// carries in, join into one latent of the whole clip, its stitched latent.
//
// The audio follows each window: a chunk's audio is a whole clip's of its window's frames, and the
// audio it carries in is a whole clip's of its carried frames, both by audio_latent_frames(), so
// each seam's audio advance is a whole number of audio latent frames, 40 ms each. At a frame rate
// that makes a seam's video advance a whole number of them too, as 97 - 25 = 72 frames are 75 at
// 24 fps, the audio stays on the video's time from seam to seam. At any other the two part at every
// seam: 113 - 25 = 88 frames are 91.67 audio latent frames at 24 fps, and the audio advances 91, so
// where the chunks join, the later chunk plays the sound it carries in 26.7 ms after the earlier
// one did, and the stitched audio latent, which joins the chunks' audio as the video's does, falls
// 26.7 ms further behind the clip's time at each seam. A run warns of it before denoising
// (chunk_audio_slip_warning).
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "kinomtl/frame_rate.hpp"

namespace kinomtl::ltx2 {

// One chunk's window on the clip's timeline, in pixel frames.
struct ChunkLayout {
    std::int64_t frames = 0;  // its window, the frames it carries in included: 8k + 1
    std::int64_t start = 0;   // the clip frame its window starts at, a multiple of 8
    std::int64_t carried_in =
        0;  // the window's leading frames, the earlier chunk's last: 0 or 8k + 1
    std::int64_t carried_out =
        0;  // its last frames, which the next chunk starts from: 0 for the last
    std::int64_t blend_out = 0;  // its decoded last frames crossfaded into the next chunk's

    // The window's latent frames, and those it carries in, which it holds fixed.
    std::int64_t latent_frames() const noexcept { return (frames - 1) / 8 + 1; }
    std::int64_t carried_latents() const noexcept {
        return carried_in == 0 ? 0 : (carried_in - 1) / 8 + 1;
    }
    // Its window's first latent frame in the stitched latent.
    std::int64_t first_latent() const noexcept { return start / 8; }
    // The clip frames it owns, after the frames it carries in: [owned_first, owned_end).
    std::int64_t owned_first() const noexcept { return start + carried_in; }
    std::int64_t owned_end() const noexcept { return start + frames; }

    bool operator==(const ChunkLayout&) const = default;
};

// The chunks of a clip of `frames` frames, 8k + 1: one chunk of the whole clip when it fits in
// `chunk_frames`, else full chunks of `chunk_frames` and, for what remains, a last one of the
// carried frames and the rest. `carry_frames` frames pass from each chunk to the next, at least
// 17 (three latent frames) and fewer than `chunk_frames`; `blend_frames` of them, 0 to
// `carry_frames`, are crossfaded where the decoded chunks meet. Throws kinomtl::Error for counts
// that are not 8k + 1 or that break those bounds.
std::vector<ChunkLayout> plan_chunks(std::int64_t frames, std::int64_t chunk_frames,
                                     std::int64_t carry_frames, std::int64_t blend_frames);

// The first chunk uses the run's prompt. The remaining chunks use at most one additional prompt
// each. The layout always has at least one chunk.
std::size_t chunk_prompts_taken(std::size_t given_prompts, std::size_t chunk_count) noexcept;

// The chunk that owns clip frame `frame`, a frame of the clip, and the frame's place in its window.
struct ChunkFrame {
    std::size_t chunk = 0;
    std::int64_t local = 0;
};
std::optional<ChunkFrame> chunk_of_frame(std::span<const ChunkLayout> chunks, std::int64_t frame);

// A chunk's audio: its first audio latent frame in the stitched audio latent, its window's audio
// latent frames, and its leading ones, the earlier chunk's last, which it holds fixed.
struct ChunkAudio {
    std::int64_t first = 0;
    std::int64_t frames = 0;
    std::int64_t carried_in = 0;

    bool operator==(const ChunkAudio&) const = default;
};

// Each chunk's audio at `fps`, and the stitched audio latent's frames: the last chunk's first and
// frames.
std::vector<ChunkAudio> plan_chunk_audio(std::span<const ChunkLayout> chunks, double fps);
std::int64_t stitched_audio_frames(std::span<const ChunkAudio> audio) noexcept;

// The warning for `chunks` whose audio, `audio` as plan_chunk_audio plans it at `rate`, parts from
// the video at a seam: where the audio's advance from one chunk to the next, in whole audio latent
// frames, does not last as long as the video's, in frames at `rate`, exactly. It names the seams
// that slip, the advances, how far the later chunk's carried sound plays after the earlier
// chunk's, which repeats that much where they join, or before it, which skips it, and, when it is
// at most 240 frames, the advance that keeps the audio on time, a multiple of how many frames.
// None for one chunk, or when every seam is on time. Throws kinomtl::Error for audio that is not
// one part per chunk, or a rate that is not positive.
std::optional<std::string> chunk_audio_slip_warning(std::span<const ChunkLayout> chunks,
                                                    std::span<const ChunkAudio> audio,
                                                    FrameRate rate);

}  // namespace kinomtl::ltx2
