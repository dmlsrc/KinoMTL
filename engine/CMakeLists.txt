# The engine: the Metal 4 runtime, the kernels, media, text and audio, and the models. Its public
# headers are in include/kinomtl/ ("kinomtl/error.hpp"); its other files are named from the
# repository root ("engine/runtime/gpu.hpp"). C++26, with Objective-C++ only where it calls an
# Objective-C API, such as Metal and AVFoundation; C frameworks are called from C++.
add_library(kinomtl_engine STATIC
  adapters/configuration.cpp
  adapters/fusion.cpp
  adapters/lora.cpp
  adapters/pattern.mm
  audio/onset.cpp
  kernels/adapter_fusion.cpp
  kernels/attention.cpp
  kernels/counts.cpp
  kernels/group_norm.cpp
  kernels/hdr.cpp
  kernels/image.cpp
  kernels/neighborhood_attention.cpp
  kernels/noise.cpp
  kernels/primaries.cpp
  kernels/product.cpp
  kernels/rank26_scheme.cpp
  kernels/rms_norm.cpp
  kernels/rope.cpp
  kernels/rows.cpp
  kernels/sampler.cpp
  kernels/sparse_attention.cpp
  kernels/spectrogram.cpp
  kernels/values.cpp
  kernels/winograd.cpp
  kernels/yuv.cpp
  layers/conv1d.cpp
  layers/scaled_stage.cpp
  layers/linear.cpp
  layers/weights.cpp
  media/audio_file_info.cpp
  media/audio_reader.mm
  media/audio_track.mm
  media/exr_file.cpp
  media/hdr_frames.cpp
  media/image_reader.cpp
  media/m4a_writer.mm
  media/png_sequence.cpp
  media/remux.mm
  media/stored_video.mm
  media/video_file_info.cpp
  media/video_probe.mm
  media/video_reader.mm
  media/video_writer.mm
  media/wav_writer.mm
  models/ltx2/adapter_keys.cpp
  models/ltx2/adapter_placement.cpp
  models/ltx2/adapter_selection.cpp
  models/ltx2/adapter_weights.cpp
  models/ltx2/audio_decode.cpp
  models/ltx2/adain.cpp
  models/ltx2/adain_stage.cpp
  models/ltx2/audio_decoder.cpp
  models/ltx2/audio_encoder.cpp
  models/ltx2/chunk_exposure.cpp
  models/ltx2/chunk_seams.cpp
  models/ltx2/chunks.cpp
  models/ltx2/coherence.cpp
  models/ltx2/conditioning.cpp
  models/ltx2/conv_video_decoder.cpp
  models/ltx2/conv_video_encoder.cpp
  models/ltx2/denoise.cpp
  models/ltx2/diffusion_video_decoder.cpp
  models/ltx2/duration_head.cpp
  models/ltx2/frame_writer.cpp
  models/ltx2/gemma.cpp
  models/ltx2/generate.cpp
  models/ltx2/hdr_recipe.cpp
  models/ltx2/image_encoding.cpp
  models/ltx2/kernels/adain.cpp
  models/ltx2/kernels/coherence.cpp
  models/ltx2/kernels/diffusion_decoder.cpp
  models/ltx2/kernels/duration.cpp
  models/ltx2/kernels/gemma.cpp
  models/ltx2/kernels/layer_tap.cpp
  models/ltx2/kernels/modulation.cpp
  models/ltx2/kernels/rank26.cpp
  models/ltx2/kernels/rank26_projection.cpp
  models/ltx2/kernels/seam.cpp
  models/ltx2/kernels/vae.cpp
  models/ltx2/kernels/vocoder.cpp
  models/ltx2/latent_adain.cpp
  models/ltx2/latents.cpp
  models/ltx2/layer_tap.cpp
  models/ltx2/model_files.cpp
  models/ltx2/output_head.cpp
  models/ltx2/refiner_files.cpp
  models/ltx2/prompt.cpp
  models/ltx2/prompt_weights.cpp
  models/ltx2/reference_encoding.cpp
  models/ltx2/rope_grid.cpp
  models/ltx2/sigma_window.cpp
  models/ltx2/spatial_upscaler.cpp
  models/ltx2/stations.cpp
  models/ltx2/streamed_bind.cpp
  models/ltx2/text_encoder.cpp
  models/ltx2/timestep.cpp
  models/ltx2/transformer.cpp
  models/ltx2/transformer_files.cpp
  models/ltx2/transformer_weights.cpp
  models/ltx2/video_decode.cpp
  models/ltx2/video_decoding.cpp
  models/ltx2/vocoder.cpp
  runtime/file_read.mm
  runtime/foundation.mm
  runtime/gpu.mm
  runtime/gpu_commands.mm
  runtime/gpu_feedback.mm
  runtime/gpu_libraries.mm
  runtime/gpu_residency.mm
  runtime/gpu_textures.mm
  runtime/process.cpp
  runtime/safetensors.cpp
  runtime/tensor.cpp
  text/bpe.cpp
  text/close_match.cpp
  text/console.cpp
  text/json.cpp
  text/numbers.cpp
  text/strings.cpp
  text/tokenizer.cpp
  text/tokenizer_json.cpp
  text/toml.cpp
  text/unicode.cpp
  text/value.cpp
  text/write.cpp
  catalog.cpp
  error.cpp
  leftovers.cpp
  onset.cpp
  staged_file.cpp
  program.cpp
  version.cpp
  whole_file.cpp)
target_include_directories(kinomtl_engine PUBLIC include "${PROJECT_SOURCE_DIR}")
target_compile_definitions(kinomtl_engine PRIVATE KINOMTL_VERSION="${PROJECT_VERSION}")
target_link_libraries(kinomtl_engine PUBLIC "-framework CoreFoundation" "-framework Foundation"
                      "-framework Metal" "-framework CoreVideo" "-framework CoreMedia"
                      "-framework AVFoundation" "-framework VideoToolbox" "-framework CoreAudio"
                      "-framework AudioToolbox" "-framework CoreGraphics" "-framework ImageIO" z)

# Kernel families: one .metallib each, embedded in the engine, which loads each by its name
# (Gpu::library). The shared families are kernels/FAMILY.metal, named FAMILY; the attention
# families build under MLX's default fast math, as the kernels they port ran (attention.metal,
# neighborhood_attention.metal, sparse_attention.metal).
foreach(family adapter_fusion group_norm hdr image noise product rms_norm rope sampler
               spectrogram values winograd yuv)
  kinomtl_add_metallib(${family}
    SOURCES kernels/${family}.metal
    INCLUDE_DIRS ${PROJECT_SOURCE_DIR}
    EMBED_IN kinomtl_engine)
endforeach()
foreach(family attention neighborhood_attention sparse_attention)
  kinomtl_add_metallib(${family}
    SOURCES kernels/${family}.metal
    INCLUDE_DIRS ${PROJECT_SOURCE_DIR}
    FLAGS -ffast-math
    EMBED_IN kinomtl_engine)
endforeach()
# LTX's own families are models/ltx2/kernels/FAMILY.metal, named ltx2_FAMILY, so that no other
# model's family takes the name.
foreach(family adain coherence diffusion_decoder duration gemma layer_tap modulation rank26
               rank26_projection seam vae vocoder)
  kinomtl_add_metallib(ltx2_${family}
    SOURCES models/ltx2/kernels/${family}.metal
    INCLUDE_DIRS ${PROJECT_SOURCE_DIR}
    EMBED_IN kinomtl_engine)
endforeach()
# The runtime's own kernel: dispatch profiling's lead dispatch.
kinomtl_add_metallib(profile
  SOURCES runtime/profile.metal
  EMBED_IN kinomtl_engine)
kinomtl_embed_metallibs(kinomtl_engine)

kinomtl_ide_sources(kinomtl_engine)
