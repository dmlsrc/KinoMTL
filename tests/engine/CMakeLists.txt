# The public API's own parts, at the engine's root.
kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine
  TESTS catalog error staged_file whole_file)
add_subdirectory(runtime)
add_subdirectory(kernels)
add_subdirectory(layers)
add_subdirectory(media)
add_subdirectory(text)
add_subdirectory(audio)
add_subdirectory(adapters)
add_subdirectory(models/ltx2)
