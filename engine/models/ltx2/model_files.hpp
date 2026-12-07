// LTX's model files, beyond what the public kinomtl/ltx2/model_files.hpp finds: a transformer
// file's generation and the video decoder a VAE file holds, read from their tensors.
#pragma once

#include <string>

#include "engine/models/ltx2/transformer_files.hpp"
#include "engine/runtime/safetensors.hpp"
#include "kinomtl/ltx2/model_files.hpp"

namespace kinomtl::ltx2 {

// The generation of a transformer's files, a native file or a Diffusers folder: LTX-2.5's hold
// the keyframe slots' learned embedding, or, in a fine-tune that leaves it out, a video
// feed-forward without biases, which LTX-2.3's has. Files without blocks, such as a checkpoint
// of text connectors alone, are LTX-2.5's only with the embedding.
ModelGeneration transformer_generation(const TransformerFiles& transformer);

// The prefix of `decoder`'s video decoder in a VAE file or checkpoint: "vae.decoder." in an LTX-2.3
// checkpoint, "decoder." in a VAE file, or "vae_decoder."; "" when it holds no such decoder. The
// conv decoder's conv_in is a convolution, conv_in.conv.weight; the diffusion decoder's a linear
// layer, conv_in.weight, in a file without the conv one.
std::string video_decoder_prefix(const runtime::SafetensorsFile& file, VideoDecoderKind decoder);

// For a refusal of `file` as `decoder`'s VAE: "; it holds the KIND video decoder, which
// --video-vae KIND decodes with" when it holds the other decoder, and "" otherwise.
std::string other_video_decoder_note(const runtime::SafetensorsFile& file,
                                     VideoDecoderKind decoder);

}  // namespace kinomtl::ltx2
