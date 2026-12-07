# The configuration the front ends share: the options and configuration files, their composition and
# checks, restarts from saved runs, run logs and output names; the options every model shares; and
# each model's options and LTX-2's known adapters and AdaIN calibration, embedded from its
# directory.
add_library(kinomtl_config STATIC
  admission.cpp
  compose.cpp
  config_file.cpp
  defaults.cpp
  environment.cpp
  field.cpp
  fingerprints.cpp
  footprint.cpp
  grammars.cpp
  inspect.cpp
  json_data.cpp
  layer_rules.cpp
  ltx2/adain.cpp
  ltx2/adain_calibration.cpp
  ltx2/adapter_records.cpp
  ltx2/adapter_report.cpp
  ltx2/binding.cpp
  ltx2/coherence.cpp
  ltx2/chunks.cpp
  ltx2/draft.cpp
  ltx2/duration.cpp
  ltx2/field_rules.cpp
  ltx2/image_conditions.cpp
  ltx2/known_adapters.cpp
  ltx2/model.cpp
  ltx2/model_sources.cpp
  ltx2/noise_levels.cpp
  ltx2/options.cpp
  ltx2/record_rules.cpp
  ltx2/reference_video.cpp
  ltx2/refiner.cpp
  ltx2/report.cpp
  ltx2/resolved_config.cpp
  ltx2/resource_only.cpp
  ltx2/restart.cpp
  ltx2/schema_files.cpp
  ltx2/sparse_attention.cpp
  ltx2/stage_adapters.cpp
  ltx2/stage_locks.cpp
  ltx2/text_to_audio.cpp
  ltx2/tiling.cpp
  model.cpp
  models.cpp
  option_text.cpp
  output_paths.cpp
  overrides.cpp
  printing.cpp
  prompt_source.cpp
  restart.cpp
  restart_selection.cpp
  run_record.cpp
  schema_reader.cpp
  self_check.cpp
  serialization.cpp
  shared_options.cpp
  starter.cpp
  support_check.cpp
  user_paths.cpp
  value_paths.cpp)
target_link_libraries(kinomtl_config PUBLIC kinomtl_engine)

# The embedded files rebuild what embeds them when they change.
set_source_files_properties(shared_options.cpp PROPERTIES OBJECT_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/options.json")
set_source_files_properties(ltx2/schema_files.cpp PROPERTIES OBJECT_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/ltx2/options.json")
set_source_files_properties(ltx2/known_adapters.cpp PROPERTIES OBJECT_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/ltx2/adapters.json")
set_source_files_properties(ltx2/adain_calibration.cpp PROPERTIES OBJECT_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/ltx2/adain.json")

# Every option name the configuration's and the command line's code use, each written
# "NAME"_option, listed at build time for the self-check (self_check.hpp) whenever that code
# changes.
file(GLOB_RECURSE named_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/config/*.cpp" "${PROJECT_SOURCE_DIR}/config/*.hpp"
  "${PROJECT_SOURCE_DIR}/cli/*.cpp" "${PROJECT_SOURCE_DIR}/cli/*.hpp")
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/named_paths.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DROOT=${PROJECT_SOURCE_DIR}"
          "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/named_paths.cpp"
          -P "${PROJECT_SOURCE_DIR}/cmake/config_names.cmake"
  DEPENDS ${named_sources} "${PROJECT_SOURCE_DIR}/cmake/config_names.cmake"
  COMMENT "Listing the option names the code uses"
  VERBATIM)
target_sources(kinomtl_config PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/named_paths.cpp")

kinomtl_ide_sources(kinomtl_config)
