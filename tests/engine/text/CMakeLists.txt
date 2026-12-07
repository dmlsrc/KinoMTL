kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine text
  TESTS console json numbers strings toml tokenizer unicode)
# tomllib's own test files, which the TOML reader is held to.
set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/toml_test.cpp" TARGET_DIRECTORY kinomtl_tests
  APPEND PROPERTY COMPILE_DEFINITIONS "KINOMTL_TOML_VECTORS=\"${CMAKE_CURRENT_SOURCE_DIR}/data/toml\"")
