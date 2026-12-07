cmake_minimum_required(VERSION 4.0)

# Run explicitly under the shared GPU lock. An unsupported detector is a failed positive
# control to record, not a passing result merely because pipeline instrumentation was enabled.
if(NOT DEFINED PROBE OR NOT EXISTS "${PROBE}")
  message(FATAL_ERROR "PROBE must name the built shader_validation_probe")
endif()
set(environment
  MTL_DEBUG_LAYER=1
  MTL_SHADER_VALIDATION=1
  MTL_SHADER_VALIDATION_DEFAULT_STATE=all
  MTL_SHADER_VALIDATION_ENABLE_PIPELINES=
  MTL_SHADER_VALIDATION_DISABLE_PIPELINES=
  MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1
  MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1
  MTL_SHADER_VALIDATION_GLOBAL_MEMORY=1
  MTL_SHADER_VALIDATION_FAIL_MODE=zerofill)
foreach(mode valid invalid)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${environment} "${PROBE}" "${mode}"
                  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error
                  TIMEOUT 15)
  message(STATUS "${mode} control status: ${status}\n${output}${error}")
  if(NOT output MATCHES "pipeline shader validation: enabled")
    message(FATAL_ERROR "the ${mode} control did not confirm pipeline instrumentation")
  endif()
  if(mode STREQUAL "valid")
    if(NOT status STREQUAL "0" OR NOT output MATCHES "shader validation control: passed")
      message(FATAL_ERROR "the valid last-element read failed")
    endif()
  else()
    set(report "${output}${error}")
    if(status STREQUAL "0" OR
       NOT report MATCHES "Invalid load in 'device' or 'constant' address space at offset 16" OR
       NOT report MATCHES "compute function: \"kinomtl_validation_read\"" OR
       NOT report MATCHES "MTLBuffer: control input, length:16,")
      message(FATAL_ERROR "the one-past-end read lacks the intended bounds diagnostic")
    endif()
  endif()
endforeach()
