kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine kernels
  TESTS attention counts group_norm hdr image neighborhood_attention noise primaries product
        rank26_scheme rms_norm rope sampler sparse_attention spectrogram values winograd yuv)

# Offsets past 2^32 elements take an 8.9 GB buffer: a check of its own, outside the core suite,
# which `cmake --build build --target check_neighborhood_attention_offsets` builds and runs. Like the
# suite, it does not start while another job holds the GPU lock.
add_executable(neighborhood_attention_offsets EXCLUDE_FROM_ALL neighborhood_attention_offsets.cpp)
target_link_libraries(neighborhood_attention_offsets PRIVATE kinomtl_engine)
add_custom_target(check_neighborhood_attention_offsets
  COMMAND "${CMAKE_COMMAND}" -DPHASE=start
          "-DSTAMP=${CMAKE_CURRENT_BINARY_DIR}/neighborhood_attention_offsets_started"
          -P "${PROJECT_SOURCE_DIR}/cmake/core_suite_guard.cmake"
  COMMAND neighborhood_attention_offsets
  DEPENDS neighborhood_attention_offsets
  USES_TERMINAL VERBATIM)
kinomtl_ide_sources(neighborhood_attention_offsets)
