# The shared layers on the kernel families, each against exact results computed on the CPU.
kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine layers
  TESTS conv1d linear scaled_stage weights)
