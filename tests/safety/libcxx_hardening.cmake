foreach(probe IN ITEMS "${VECTOR}" "${SPAN}")
  execute_process(COMMAND "${probe}" RESULT_VARIABLE valid
                  OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT valid STREQUAL "0")
    message(FATAL_ERROR "valid container access failed: ${valid}\n${output}${error}")
  endif()
  execute_process(COMMAND "${probe}" invalid RESULT_VARIABLE invalid
                  OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT invalid MATCHES "^(SIGTRAP|Trace/BPT trap)$")
    message(FATAL_ERROR "out-of-range access did not trap: ${invalid}\n${output}${error}")
  endif()
endforeach()
message(STATUS "optimized vector/span accesses: valid succeeds, out-of-range traps")
