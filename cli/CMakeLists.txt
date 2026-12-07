# What every command-line program shares: `kinomtl`'s options and their help, options declared once
# with their help, usage errors, progress lines and their console log, the GPU lock, and the signal
# handling that removes what a run leaves behind. The runner and the developer commands build on
# it.
add_library(kinomtl_cli STATIC
  generate_arguments.cpp
  generate_help.cpp
  gpu_lock.cpp
  options.cpp
  progress.cpp
  signal_cleanup.cpp)
target_link_libraries(kinomtl_cli PUBLIC kinomtl_config)

kinomtl_ide_sources(kinomtl_cli)
