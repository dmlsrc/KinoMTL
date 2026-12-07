# One policy for the library, programs, tests, and generated host sources.
set(KINOMTL_SAFETY_PROFILE standard CACHE STRING "Host memory-safety profile")
set(profiles standard asan-ubsan tsan)
set_property(CACHE KINOMTL_SAFETY_PROFILE PROPERTY STRINGS ${profiles})
add_compile_options("$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:-Werror=unsafe-buffer-usage>")
if(NOT KINOMTL_SAFETY_PROFILE IN_LIST profiles)
  message(FATAL_ERROR "Unknown KINOMTL_SAFETY_PROFILE: ${KINOMTL_SAFETY_PROFILE}")
endif()

if(NOT KINOMTL_SAFETY_PROFILE STREQUAL "standard")
  if(KINOMTL_SAFETY_PROFILE STREQUAL "asan-ubsan")
    set(instrumentation -fsanitize=address,undefined)
  else()
    set(instrumentation -fsanitize=thread)
  endif()
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:-O1;-g;-fno-omit-frame-pointer;${instrumentation};-fno-sanitize-recover=all>")
  add_link_options("$<$<LINK_LANGUAGE:CXX,OBJCXX>:${instrumentation};-fno-sanitize-recover=all>")
endif()

if(CMAKE_GENERATOR STREQUAL "Xcode")
  # Xcode emits the macro from this setting. A second definition would conflict with its defaults.
  set(CMAKE_XCODE_ATTRIBUTE_CLANG_CXX_STANDARD_LIBRARY_HARDENING fast)
else()
  add_compile_definitions(
    "$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST>")
endif()

# The core suite checks every host command. Xcode's build log supplies this evidence separately.
if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export commands for the host policy gate" FORCE)
endif()
