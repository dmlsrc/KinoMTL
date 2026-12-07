# A test-only model through the generic configuration: its options file, embedded, and its parts,
# in this directory of their own.
kinomtl_add_tests(
  LIBS kinomtl_cli
  LABELS config cli
  TESTS probe_model)
set_source_files_properties(probe_model_test.cpp TARGET_DIRECTORY kinomtl_tests PROPERTIES
  OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/options.json")
