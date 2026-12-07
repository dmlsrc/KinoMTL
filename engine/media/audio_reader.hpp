// Audio in: a sound file's samples, for a run that holds its sound fixed and makes a video to
// match. The first audio track of any file AVFoundation reads (WAV, AIFF and CAF at any bit depth,
// M4A with AAC or Apple Lossless, MP3, and the sound track of an MP4 or MOV video) is decoded by
// AVAssetReader through an AVAssetReaderTrackOutput to interleaved F32 PCM, [frames][channels], at
// the rate it decodes to, the track's own: nothing is resampled. An HE-AAC track stores half its
// rate and decodes to the whole, which AVAssetReaderAudioMixOutput would not, and HE-AAC v2's
// stores one channel and decodes to two. A track's stored channels and rate are those it decodes
// to: the richest format its description gives that the system decodes.
//
// The frames are what plays, from the start of the track's presentation, as AVAssetReader presents
// it: the encoder's priming removed and a trimmed start honored, by an edit list or by the gapless
// metadata (iTunSMPB) that AVAssetWriter and AVAudioFile write in place of one; an empty edit at
// the start played as silence; and nothing past the track's end. AVAssetReader decodes past the end
// of some tracks, HE-AAC's and MP3's among them, on some reads and not others, so what it returns
// there is dropped and every read gives the same frames. AVFoundation is asked for precise timing,
// which for an MP3 scans the file once (about 50 ms for an hour), so an MP3's end is exact: at a
// variable bit rate, which AVFoundation otherwise estimates from the first frames, and with the
// encoder delay and padding a LAME header gives.
//
// One or two channels are read as stored. More are mixed to stereo by AVFoundation by the speaker
// positions their layout names: a front side at full level, a center into both sides and a side's
// surround and back channels into it at 0.7071 (-3 dB), the LFE left out, and the sum not
// normalized, so a loud mix can exceed full scale. For 5.1, L + 0.7071 (C + Ls) and
// R + 0.7071 (C + Rs). A layout that names no positions Core Audio can mix, as discrete channels
// do (which AVFoundation mixes to silence), gives its first two channels as left and right, as
// AVFoundation reads a track with no layout.
//
// AVAssetReader fails on media data that ends early, but reads a track whose edits promise more
// than its media holds to where the media ends without an error: samples that end before the
// track does by more than a packet, or than a tick of the time its end counts in, which an edit's
// end may be rounded up to, are refused as a file cut short.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>

namespace kinomtl::media {

// A file's first audio track as read_audio reads it.
struct AudioInfo {
    std::int64_t frames = 0;  // from the start, at most the probe's cap
    int sample_rate = 0;      // Hz, a whole number
    int channels = 0;         // as read: 1, or 2 for a stereo or mixed track
    int stored_channels = 0;  // as stored, in the richest format decoded: HE-AAC v2's 2
};

// The first audio track of `path` as read_audio reads it: its rate, its channels, and the frames
// it holds from its start, counting at most ceil(max_seconds x rate), so a long file probed for a
// short run decodes only what it needs; infinity counts them all. Throws kinomtl::Error, naming
// "the audio PATH", for a max_seconds that is not positive, a path that is not a file, a file with
// no audio track or one AVFoundation cannot read, a track that holds no samples, a rate that is not
// a whole number of Hz, a decode that fails, and a file cut short.
AudioInfo probe_audio(const std::filesystem::path& path, double max_seconds);

// Decodes the first `frames` frames of `path`'s first audio track into `destination`, exactly
// frames x channels floats, interleaved, channels as probe_audio reads them; probe_audio's frames
// are there to read. Each decoded buffer is copied once, from AVAssetReader's sample buffer into
// place. Throws kinomtl::Error as probe_audio does, and for no frames, a destination of another
// size or a file that holds fewer frames, leaving `destination` partly written.
void read_audio(const std::filesystem::path& path, std::int64_t frames,
                std::span<float> destination);

}  // namespace kinomtl::media
