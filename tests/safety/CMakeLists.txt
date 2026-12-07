# Standard-profile probes use -O2 even in Xcode Debug; instrumented profiles retain their -O1.
foreach(kind vector span)
  add_executable(libcxx_${kind}_probe libcxx_probe.cpp)
  target_compile_options(libcxx_${kind}_probe PRIVATE
    "$<$<STREQUAL:${KINOMTL_SAFETY_PROFILE},standard>:-O2>")
  target_compile_definitions(libcxx_${kind}_probe PRIVATE NDEBUG)
endforeach()
target_compile_definitions(libcxx_span_probe PRIVATE KINOMTL_SPAN_PROBE)

add_test(NAME libcxx_hardening
         COMMAND "${CMAKE_COMMAND}" "-DVECTOR=$<TARGET_FILE:libcxx_vector_probe>"
                 "-DSPAN=$<TARGET_FILE:libcxx_span_probe>"
                 -P "${CMAKE_CURRENT_SOURCE_DIR}/libcxx_hardening.cmake")
set_tests_properties(libcxx_hardening PROPERTIES
  FIXTURES_REQUIRED core_suite TIMEOUT 30 LABELS safety)

# CMake exports compilation databases for these generators. Xcode invocations are checked
# from its verbose build output during validation.
if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
  add_test(NAME safety_flags
           COMMAND "${CMAKE_COMMAND}"
                   "-DCOMPILE_COMMANDS=${PROJECT_BINARY_DIR}/compile_commands.json"
                   "-DPROFILE=${KINOMTL_SAFETY_PROFILE}"
                   -P "${PROJECT_SOURCE_DIR}/cmake/check_safety_flags.cmake")
  set_tests_properties(safety_flags PROPERTIES
    FIXTURES_REQUIRED core_suite TIMEOUT 30 LABELS safety)
  # The owners' view accessors refuse a temporary owner: dangling_probe.cpp, which no target
  # builds, must fail with an engine source's command on exactly its marked lines.
  add_test(NAME dangling_views
           COMMAND "${CMAKE_COMMAND}"
                   "-DCOMPILE_COMMANDS=${PROJECT_BINARY_DIR}/compile_commands.json"
                   "-DPROBE=${CMAKE_CURRENT_SOURCE_DIR}/dangling_probe.cpp"
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/dangling_views.cmake")
  set_tests_properties(dangling_views PROPERTIES
    FIXTURES_REQUIRED core_suite TIMEOUT 30 LABELS safety)
endif()

if(NOT KINOMTL_SAFETY_PROFILE STREQUAL "standard")
  if(KINOMTL_SAFETY_PROFILE STREQUAL "asan-ubsan")
    add_executable(sanitizer_probe address_probe.cpp)
  else()
    add_executable(sanitizer_probe thread_probe.cpp)
  endif()
  add_test(NAME sanitizer_controls
           COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:sanitizer_probe>"
                   "-DPROFILE=${KINOMTL_SAFETY_PROFILE}"
                   -P "${CMAKE_CURRENT_SOURCE_DIR}/sanitizer_controls.cmake")
  set_tests_properties(sanitizer_controls PROPERTIES
    FIXTURES_REQUIRED core_suite TIMEOUT 30 LABELS safety)
endif()
