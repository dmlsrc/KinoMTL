# The runner, kinomtl: runs a model and inspects its configuration. Its library holds everything
# but main, for the tests. The program lands in the build directory's top, as build/kinomtl, and
# its Xcode scheme runs it with --version.
add_library(kinomtl_runner STATIC
  config_command.cpp
  ltx2/command.cpp
  ltx2/console.cpp
  ltx2/plan.cpp
  ltx2/receipts.cpp
  ltx2/run_log.cpp
  new_file.cpp)
target_link_libraries(kinomtl_runner PUBLIC kinomtl_cli)

add_executable(kinomtl main.cpp)
set_target_properties(kinomtl PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
  XCODE_SCHEME_ARGUMENTS --version)
target_link_libraries(kinomtl PRIVATE kinomtl_runner)

kinomtl_ide_sources(kinomtl_runner kinomtl)
