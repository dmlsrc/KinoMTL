kinomtl_add_tests(
  LIBS kinomtl_config
  LABELS config
  TESTS adapter_report fingerprints known_adapters output_paths prompt_source run_record
        schema_reader self_check user_paths)
# The configuration composed from a command line, as the runner composes it; and a model, which
# composition, its printing, config inspect and the help take.
kinomtl_add_tests(
  LIBS kinomtl_cli
  LABELS config cli
  TESTS adain adapter_records coherence_config generate_config generate_options image_conditions
        model refiner stage_adapters)
add_subdirectory(probe)
