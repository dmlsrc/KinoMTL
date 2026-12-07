# Validate coverage bookkeeping against the libraries and tests CMake actually registered.
# library_test compares the resulting names with MTLLibrary's compiled exports; source regexes
# cannot reliably identify the exports of templated kernels and macro-generated declarations.
function(kinomtl_metal_contracts manifest libraries tests output)
  file(READ "${manifest}" contracts)
  string(JSON schema GET "${contracts}" schema)
  if(NOT schema EQUAL 1)
    message(FATAL_ERROR "unsupported Metal contract schema: ${schema}")
  endif()
  string(JSON library_count LENGTH "${contracts}" libraries)
  if(library_count EQUAL 0)
    message(FATAL_ERROR "Metal contracts have no libraries")
  endif()
  set(listed "")
  set(entries "")
  set(names "")
  math(EXPR last_library "${library_count} - 1")
  foreach(index RANGE ${last_library})
    string(JSON library MEMBER "${contracts}" libraries ${index})
    if(NOT library MATCHES "^[a-z][a-z0-9_]*$")
      message(FATAL_ERROR "invalid Metal contract library: ${library}")
    endif()
    list(APPEND listed "${library}")
    string(APPEND names "    std::string_view{\"${library}\"},\n")
    string(JSON count LENGTH "${contracts}" libraries "${library}")
    if(count EQUAL 0)
      message(FATAL_ERROR "Metal contract library ${library} has no entry points")
    endif()
    math(EXPR last_entry "${count} - 1")
    foreach(entry_index RANGE ${last_entry})
      string(JSON entry MEMBER "${contracts}" libraries "${library}" ${entry_index})
      if(NOT entry MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
        message(FATAL_ERROR "invalid Metal entry-point name: ${library}/${entry}")
      endif()
      string(JSON test_count LENGTH "${contracts}" libraries "${library}" "${entry}")
      if(test_count EQUAL 0)
        message(FATAL_ERROR "Metal entry point ${library}/${entry} has no mapped test")
      endif()
      math(EXPR last_test "${test_count} - 1")
      foreach(test_index RANGE ${last_test})
        string(JSON test GET "${contracts}" libraries "${library}" "${entry}" ${test_index})
        if(NOT test IN_LIST tests)
          message(FATAL_ERROR "Metal entry point ${library}/${entry} maps unregistered test ${test}")
        endif()
      endforeach()
      string(APPEND entries "    MetalContract{\"${library}\", \"${entry}\"},\n")
    endforeach()
  endforeach()
  list(SORT listed)
  list(SORT libraries)
  if(NOT listed STREQUAL libraries)
    message(FATAL_ERROR "Metal contract libraries (${listed}) differ from embedded libraries (${libraries})")
  endif()
  if(NOT output STREQUAL "")
    file(CONFIGURE OUTPUT "${output}" @ONLY CONTENT [=[
// Generated from the checked Metal contract map. The runtime test reads actual compiled exports.
#pragma once
#include <array>
#include <string_view>
namespace kinomtl::test {
struct MetalContract {
    std::string_view library;
    std::string_view entry_point;
};
inline constexpr std::array kMetalLibraries{
@names@};
inline constexpr std::array kMetalContracts{
@entries@};
}  // namespace kinomtl::test
]=])
  endif()
endfunction()

function(kinomtl_collect_tests directory result)
  get_property(tests DIRECTORY "${directory}" PROPERTY TESTS)
  get_property(children DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(child IN LISTS children)
    kinomtl_collect_tests("${child}" child_tests)
    list(APPEND tests ${child_tests})
  endforeach()
  set(${result} "${tests}" PARENT_SCOPE)
endfunction()
