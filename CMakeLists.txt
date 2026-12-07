cmake_minimum_required(VERSION 4.0...4.4)

# macOS 27 on Apple silicon is the floor. Both must be set before project().
set(CMAKE_OSX_DEPLOYMENT_TARGET "27.0" CACHE STRING "Minimum macOS version")
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture")

project(KinoMTL VERSION 0.1.0 LANGUAGES CXX OBJCXX)

option(KINOMTL_WERROR "Treat compiler warnings as errors" ON)

# Optimized with debug information (-O2 -g) when no build type is given, for the library, the CLI
# and the tests alike. The Xcode generator is multi-config and keeps its Debug configuration for
# the debugger.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 26)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

# ARC for every Objective-C++ file: an Xcode build setting under the Xcode generator, a compiler
# flag under the others. The Xcode generator also writes a scheme per target, for the debugger.
if(CMAKE_GENERATOR STREQUAL "Xcode")
  set(CMAKE_XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC YES)
  set(CMAKE_XCODE_GENERATE_SCHEME ON)
else()
  string(APPEND CMAKE_OBJCXX_FLAGS " -fobjc-arc")
endif()

add_compile_options(-Wall -Wextra "$<$<BOOL:${KINOMTL_WERROR}>:-Werror>")

include(cmake/kinomtl_metal.cmake)
include(cmake/kinomtl_safety.cmake)
include(cmake/kinomtl_ide.cmake)

# Four parts, each a directory whose files are named from the repository root
# ("engine/runtime/gpu.hpp"): the engine; the configuration its front ends share; the command-line
# tool, kinomtl; and the developer tool, kinomtl-dev. The source gates hold each part to the parts
# it may include (cmake/source_gates.cmake).
add_subdirectory(engine)
add_subdirectory(config)
add_subdirectory(cli)
add_subdirectory(runner)
add_subdirectory(dev)

enable_testing()
add_subdirectory(tests)

kinomtl_ide_folders("${PROJECT_SOURCE_DIR}")
