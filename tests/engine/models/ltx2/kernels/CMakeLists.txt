# LTX's own kernel families, each against exact results computed on the CPU.
kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine ltx2 kernels
  TESTS coherence diffusion_decoder gemma modulation rank26 rank26_projection vae vocoder_kernels)
