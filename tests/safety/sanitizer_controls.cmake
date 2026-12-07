cmake_minimum_required(VERSION 4.0)

execute_process(COMMAND "${PROBE}" RESULT_VARIABLE valid
                OUTPUT_VARIABLE output ERROR_VARIABLE error)
file(WRITE "${PROFILE}-valid.log" "result: ${valid}\n${output}${error}")
if(NOT valid STREQUAL "0" OR error MATCHES "(Sanitizer|runtime error:)")
  message(FATAL_ERROR "valid sanitizer control failed: ${valid}\n${output}${error}")
endif()

function(expect_diagnostic name pattern)
  execute_process(COMMAND "${PROBE}" ${ARGN} RESULT_VARIABLE result
                  OUTPUT_VARIABLE output ERROR_VARIABLE error)
  file(WRITE "${PROFILE}-${name}.log" "result: ${result}\n${output}${error}")
  if(result STREQUAL "0" OR NOT error MATCHES "${pattern}")
    message(FATAL_ERROR "missing expected '${pattern}': ${result}\n${output}${error}")
  endif()
endfunction()

if(PROFILE STREQUAL "asan-ubsan")
  expect_diagnostic(heap "AddressSanitizer: heap-buffer-overflow" overflow)
  expect_diagnostic(integer "runtime error: signed integer overflow" overflow undefined)
elseif(PROFILE STREQUAL "tsan")
  expect_diagnostic(race "ThreadSanitizer: data race" race)
else()
  message(FATAL_ERROR "unknown sanitizer profile: ${PROFILE}")
endif()
message(STATUS "${PROFILE}: valid control clean; intended invalid accesses diagnosed")
