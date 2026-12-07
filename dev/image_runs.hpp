// `kinomtl-dev encode-image`: one image's condition latent, as generate encodes an image for a
// stage, written out; and `kinomtl-dev encode-video`, an HDR conversion's reference latent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

#include "engine/kernels/hdr.hpp"
#include "engine/kernels/image.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::dev {

struct ImageEncodeRequest {
    std::filesystem::path vae;  // an LTX-2.3 checkpoint or LTX-2.5's conv VAE file
    std::filesystem::path image;
    std::int64_t width = 0;  // the stage's size, multiples of 32
    std::int64_t height = 0;
    // A new safetensors file: `latent`, F32 [1, 128, 1, height / 32, width / 32], as a
    // media-conditioning sidecar holds an image's encoding (its condition_N_latent); with
    // `pixels`, also `pixels`, F16 [1, 3, 1, height, width], the encoder's input in [-1, 1].
    std::filesystem::path output;
    bool pixels = false;
    // What an EXR image's samples hold, as generate's --hdr says; an EXR needs it.
    std::optional<kernels::HdrAuthoring> hdr;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct ImageEncodeReport {
    std::int64_t stored_width = 0;  // the image as stored, and its EXIF orientation
    std::int64_t stored_height = 0;
    int orientation = 1;
    double read_seconds = 0.0;    // decoding the file
    double bind_seconds = 0.0;    // binding the encoder's weights
    double encode_seconds = 0.0;  // preparing and encoding
    std::size_t scratch_bytes = 0;
};

// Throws kinomtl::Error for a file that is not an image, a size the encoder does not take, an
// output that exists, or a GPU error; the output appears only once whole.
ImageEncodeReport run_image_encode(const ImageEncodeRequest& request);

struct VideoEncodeRequest {
    std::filesystem::path vae;  // an LTX-2.3 checkpoint or LTX-2.5's conv VAE file
    std::filesystem::path video;
    std::int64_t width = 0;  // the stage's size, multiples of 32
    std::int64_t height = 0;
    std::int64_t frames = 0;  // the run's, 1 + 8k
    // The adapter's working signal: LTX-2.3's LogC3 takes the codes as decoded, LTX-2.5's ACEScct
    // takes them re-encoded as ACEScct.
    kernels::HdrWorking working = kernels::HdrWorking::acescct;
    kernels::ReferenceFit fit = kernels::ReferenceFit::pad;
    // The encoder's layers that keep their Winograd-transformed input in FP32.
    ltx2::Fp32Transforms fp32_transforms = ltx2::Fp32Transforms::none;
    // A new safetensors file: `latent`, F32 [1, 128, 1 + k, height / 32, width / 32]; with
    // `pixels`, also `pixels`, F16
    // [1, 3, frames, height, width], the encoder's input in [-1, 1].
    std::filesystem::path output;
    bool pixels = false;
    // The output's leftovers host (kinomtl/leftovers.hpp); with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

struct VideoEncodeReport {
    std::int64_t frame_width = 0;  // the decoded frames, as shown
    std::int64_t frame_height = 0;
    double bind_seconds = 0.0;    // binding the encoder's weights
    double encode_seconds = 0.0;  // decoding, preparing and encoding
    std::size_t scratch_bytes = 0;
};

// Throws kinomtl::Error for a video AVFoundation cannot decode or that is tagged HDR, one that
// does not cover the frames, a size or frame count the encoder does not take, an output that
// exists, or a GPU error; the output appears only once whole.
VideoEncodeReport run_video_encode(const VideoEncodeRequest& request);

}  // namespace kinomtl::dev
