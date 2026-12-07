kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine runtime
  TESTS commit_error file_read library residency safetensors tensor timing)

# A separate executable owns the control's embedded library table. The engine archive's
# ordinary table is not linked into this probe; product programs retain their 17 libraries.
add_executable(shader_validation_probe shader_validation_probe.cpp)
target_link_libraries(shader_validation_probe PRIVATE kinomtl_engine)
kinomtl_add_metallib(shader_validation_control
  SOURCES shader_validation_control.metal
  EMBED_IN shader_validation_probe)
kinomtl_embed_metallibs(shader_validation_probe)
kinomtl_ide_sources(shader_validation_probe)

add_custom_target(check_shader_validation
  COMMAND "${CMAKE_COMMAND}" -DPHASE=start
          "-DSTAMP=${CMAKE_CURRENT_BINARY_DIR}/shader_validation_started"
          -P "${PROJECT_SOURCE_DIR}/cmake/core_suite_guard.cmake"
  COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:shader_validation_probe>"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/shader_validation.cmake"
  COMMAND "${CMAKE_COMMAND}" -DPHASE=finish
          "-DSTAMP=${CMAKE_CURRENT_BINARY_DIR}/shader_validation_started"
          -P "${PROJECT_SOURCE_DIR}/cmake/core_suite_guard.cmake"
  DEPENDS shader_validation_probe
  USES_TERMINAL VERBATIM)
