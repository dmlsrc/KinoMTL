// Video in: an HDR conversion's reference video through AVFoundation. Its first video track is
// decoded in presentation order by AVAssetReaderVideoCompositionOutput, through the asset's own
// composition, which applies the track's orientation, into BGRA IOSurface pixel buffers that a
// kernel reads as textures with no copy and no color management: the codes are the decoder's. A
// track tagged with BT.2020 primaries or matrix, or with an HLG or PQ transfer, is refused: a
// reference is SDR Rec.709.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>

#include "engine/runtime/gpu.hpp"

namespace kinomtl::media {

class VideoReader {
   public:
    // Opens `path` and starts decoding its first video track. Throws kinomtl::Error for a path
    // that is not a file, a file with no video track or one tagged HDR, or one AVFoundation cannot
    // decode.
    VideoReader(runtime::Gpu& gpu, const std::filesystem::path& path);
    VideoReader(const VideoReader&) = delete;
    VideoReader& operator=(const VideoReader&) = delete;
    // Stops decoding. Textures it returned stay valid.
    ~VideoReader();

    // The next frame as shown, or an invalid texture after the last: a texture over its pixel
    // buffer in PlaneFormat::rgba8_uint, whose four channels hold its B, G, R and A codes. The
    // texture holds the pixel buffer while it or committed work uses it, away from the decoder's
    // pool, so a reader of many frames lets each go once its work is committed. Throws
    // kinomtl::Error if decoding fails.
    runtime::Texture next();
    // The frames next() has returned.
    std::int64_t frames() const noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace kinomtl::media
