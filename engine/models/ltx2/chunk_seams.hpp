// Where a chunked run's chunks meet (chunks.hpp): their decoded frames joined over the frames they
// share, and their audio joined on the clip's time, as the Lightricks reference joins them
// (ltx-pipelines chunks/operators.py, decode_chunks).
#pragma once

#include <cstdint>
#include <span>

#include "engine/kernels/values.hpp"
#include "engine/models/ltx2/audio_decode.hpp"
#include "engine/models/ltx2/chunks.hpp"
#include "engine/models/ltx2/kernels/seam.hpp"
#include "engine/models/ltx2/video_decoding.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/frame_rate.hpp"

namespace kinomtl::ltx2 {

// A chunked run's frames decoded chunk by chunk, each chunk's frames from 0 at the start of its
// window, joined in clip order into `out`. Of each chunk's frames, those it carries in are the
// earlier chunk's last: the first of them, all but the seam's blended ones (the earlier chunk's
// blend_out), are dropped, and the blended ones crossfaded into the earlier chunk's held frames
// (encode_crossfade), which then go on. The chunk's own frames go on, but for its last blend_out,
// held for the next seam. Frames go on as runs of the decoder's views or of the held frames, each
// with its clip frame.
class ChunkSeams : public FrameSink {
   public:
    // Holds up to `most_blend` frames of height x width.
    ChunkSeams(runtime::Gpu& gpu, FrameSink& out, std::int64_t height, std::int64_t width,
               std::int64_t most_blend);

    // Starts `chunk`, after the earlier chunk's frames have all arrived.
    void begin(const ChunkLayout& chunk);
    // Takes the started chunk's frames from `first_frame` in its window, in order.
    void consume(const runtime::TensorView& frames, std::int64_t first_frame) override;
    // Ends the last chunk; throws kinomtl::Error when frames are still held or unblended.
    void finish() const;

   private:
    runtime::TensorView held_frames(std::int64_t first, std::int64_t count) const;
    void blend(const runtime::TensorView& incoming, std::int64_t index);
    void hold(const runtime::TensorView& incoming, std::int64_t index);

    runtime::Gpu& gpu_;
    FrameSink& out_;
    kernels::ValueKernels values_;
    SeamKernels seam_;
    std::int64_t height_;
    std::int64_t width_;
    runtime::Buffer frames_;  // the frames held for the next seam, and blended there
    ChunkLayout chunk_;
    std::int64_t blend_in_ = 0;
    std::int64_t blended_ = 0;
    std::int64_t held_ = 0;
};

// The audio crossfade where two chunks meet, the Lightricks reference's AUDIO_SEAM_CROSSFADE_MS.
inline constexpr double kAudioSeamSeconds = 0.040;

// A chunked run's audio, each chunk's decoded on its own (`parts`, in order), joined on the clip's
// time at `rate`: chunk k's samples sit from its window's start, round(start / fps * sample rate),
// so each chunk's audio stays on its own frames. Chunk k's take over halfway through the frames it
// carries in, which both chunks' audio holds, the earlier chunk's latents held fixed in the later
// one: the causal decode of a chunk's audio ends up to 30 ms before its window, and starts its
// later chunk's samples from no context. The 40 ms before that boundary mix the two with an
// equal-power crossfade (cos out, sin in, over linspace(0, 1)), as the reference's
// _crossfade_audio_seam does. It ends where the last chunk's samples end. The parts' GPU writes
// must have finished. The samples are joined on the CPU: a few megabytes of PCM, in the pages the
// writers read them from. Throws kinomtl::Error for parts that do not match the chunks, or a part
// that does not cover its span.
DecodedAudio stitch_audio(runtime::Gpu& gpu, std::span<const DecodedAudio> parts,
                          std::span<const ChunkLayout> chunks, const FrameRate& rate);

}  // namespace kinomtl::ltx2
