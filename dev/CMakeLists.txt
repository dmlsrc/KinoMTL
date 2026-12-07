# The developer commands, kinomtl-dev: KinoMTL's parts run alone. Its library holds the runs and the
# commands, each with its options declared once, for the tests. The program lands beside kinomtl, as
# build/kinomtl-dev.
add_library(kinomtl_dev STATIC
  adain_command.cpp
  adapter_bench_run.cpp
  audio_runs.cpp
  coherence_command.cpp
  commands.cpp
  decode_command.cpp
  denoise_command.cpp
  duration_command.cpp
  encode_audio_command.cpp
  encode_image_command.cpp
  encode_video_command.cpp
  gauge_command.cpp
  gemma_command.cpp
  image_runs.cpp
  kernel_command.cpp
  kernel_runs.cpp
  noise_command.cpp
  sampling_runs.cpp
  text_command.cpp
  text_runs.cpp
  tokenize_command.cpp
  transformer_command.cpp
  transformer_run.cpp
  upscale_command.cpp)
target_link_libraries(kinomtl_dev PUBLIC kinomtl_cli)

add_executable(kinomtl-dev main.cpp)
set_target_properties(kinomtl-dev PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
  XCODE_SCHEME_ARGUMENTS --version)
target_link_libraries(kinomtl-dev PRIVATE kinomtl_dev)

kinomtl_ide_sources(kinomtl_dev kinomtl-dev)

# Isolated real-factor fusion measurements; never part of the core test inventory. The measurement
# itself is the library's (adapter_bench_run.hpp), where a test runs it on a small FP8 checkpoint.
add_executable(kinomtl-adapter-bench EXCLUDE_FROM_ALL adapter_bench.cpp)
set_target_properties(kinomtl-adapter-bench PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(kinomtl-adapter-bench PRIVATE kinomtl_dev)
kinomtl_ide_sources(kinomtl-adapter-bench)

# Sparse, dense and neighborhood attention on a saved capture, timed; never part of the core test
# inventory.
add_executable(kinomtl-attention-bench EXCLUDE_FROM_ALL attention_bench.cpp)
set_target_properties(kinomtl-attention-bench PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(kinomtl-attention-bench PRIVATE kinomtl_engine)
kinomtl_ide_sources(kinomtl-attention-bench)

# The diffusion video decoder's passes on synthetic inputs of a stage's shape, timed; never part of
# the core test inventory.
add_executable(kinomtl-diffusion-passes-bench EXCLUDE_FROM_ALL diffusion_passes_bench.cpp)
set_target_properties(kinomtl-diffusion-passes-bench PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(kinomtl-diffusion-passes-bench PRIVATE kinomtl_engine)
kinomtl_ide_sources(kinomtl-diffusion-passes-bench)
