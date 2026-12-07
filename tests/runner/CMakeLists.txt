kinomtl_add_tests(
  LIBS kinomtl_runner
  LABELS runner ltx2
  TESTS config_command ltx2_console ltx2_request ltx2_run_log)
kinomtl_add_tests(
  LIBS kinomtl_runner
  LABELS runner
  TESTS new_file)

# The command shape: --help without a model chosen is the root help, with one that model's; generate
# is no command; a run without a prompt is refused, under an empty environment, so that no variable
# gives it a prompt or a restart; config inspect lists one option, and refuses one the model lacks;
# config init refuses a path that exists, here the test's own directory; with unknown_keys = "warn",
# --print-config shows the unknown variable it skipped.
add_test(NAME runner_root_help COMMAND kinomtl --help)
add_test(NAME runner_model_help COMMAND kinomtl --model ltx2 --help)
add_test(NAME runner_no_generate COMMAND kinomtl generate --prompt a)
# Isolate configuration variables while retaining system tools for sanitizer symbolization.
add_test(NAME runner_no_prompt COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>)
# Custom decode tiles the conv decoder would refuse only after the denoising, 32 frames overlapping
# by 16 over a given 721 frames, are refused as the run starts, before its model files are looked
# up, in the decoder's words: under an empty environment none are found, so the run would otherwise
# stop at that lookup.
add_test(NAME runner_decode_tiles_refused
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --frames 721 --vae-temporal-tile-frames 32 --vae-temporal-overlap-frames 16)
# An HDR conversion needs no prompt, and its reference must exist before anything loads.
add_test(NAME runner_missing_reference
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --hdr ACESCCT --hdr-reference missing.mp4
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME runner_missing_sdr_reference_video
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --reference-video missing-guide.mp4
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME runner_sdr_reference_video_needs_prompt
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --reference-video guide.mp4)
add_test(NAME runner_inspect_option COMMAND kinomtl config inspect --option seed)
add_test(NAME runner_inspect_unknown COMMAND kinomtl config inspect --option nonesuch)
add_test(NAME runner_init_refused COMMAND kinomtl config init --output .
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME runner_unknown_keys_warn
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin KINOMTL_UNKNOWN_KEYS=warn KINOMTL_LTX2_WIDHT=1 $<TARGET_FILE:kinomtl>
          --print-config --only-non-defaults)
# --print-config resolves a run for the model files' generation, else the one named, else LTX-2.5,
# and a refusal the run would give is a comment, never the print's: an LTX-2.3 HDR conversion's two
# stages take --adain, and LTX-2.5's one stage would refuse it.
add_test(NAME runner_print_config_generation
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --model-generation 2.3 --hdr ACESCCT --hdr-reference sdr.mp4 --adain 0.5 --print-config)
add_test(NAME runner_print_config_refusal
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --hdr ACESCCT --hdr-reference sdr.mp4 --adain 0.5 --print-config)
# --print-config shows each stage's temporal coherence as the run resolves it, its steps by the
# window's bands, the window high to low though its band was given low to high.
add_test(NAME runner_print_config_coherence
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --draft-steps 4 --draft-coherence 4 --draft-coherence-sigma-window 0:0.99
          --print-config)
# --print-config writes an adapter's window high to low, in the configuration and in what a run
# of it resolves, alongside the evaluated strengths by step.
add_test(NAME runner_print_config_adapter_steps
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --draft-steps 4 --adapter a.safetensors:1:0
          --adapter-stage1-sigma-window 0:0.909375 --adapter b.safetensors:1:0
          --adapter-stage1-steps 0,0,1,0.5 --print-config --only-non-defaults)
add_test(NAME runner_print_config_stage_adapter_steps
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --model-generation 2.5 --draft sol25-adapter --draft-steps 2
          --draft-adapter sol.safetensors --draft-adapter-step-strengths 0,1
          --refiner sol25-adapter --refiner-steps 1 --refiner-adapter sol.safetensors
          --refiner-adapter-sigma-window 0.909375:0@0.8 --print-config --only-non-defaults)
# A window must hit a starting sigma in an executed stage. A matched band at zero and an
# all-zero list are valid, and a stopped draft does not need a matching refine window.
add_test(NAME runner_print_config_draft_adapter_window_refusal
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --model-generation 2.5 --draft-steps 2 --draft-adapter sol25
          --draft-adapter-sigma-window 0.8:0.7 --print-config)
add_test(NAME runner_print_config_refiner_adapter_window_refusal
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --model-generation 2.5 --refiner-steps 1 --refiner-adapter sol25
          --refiner-adapter-sigma-window 0.8:0.7 --print-config)
add_test(NAME runner_print_config_adapter_zero_steps
  COMMAND /usr/bin/env -i PATH=/usr/bin:/bin $<TARGET_FILE:kinomtl>
          --prompt a --model-generation 2.5 --draft-steps 2 --stop-after stage-1
          --draft sol25-adapter --draft-adapter sol.safetensors
          --draft-adapter-sigma-window 0.909375:0@0 --adapter off.safetensors:1:0
          --adapter-stage1-steps 0,0 --adapter skipped.safetensors:0:1
          --adapter-stage2-sigma-window 0.8:0.79 --print-config --only-non-defaults)
set_tests_properties(runner_root_help PROPERTIES
  PASS_REGULAR_EXPRESSION "\nModels:\n  ltx2  generate distilled LTX-2.3/LTX-2.5 video\n")
set_tests_properties(runner_model_help PROPERTIES
  PASS_REGULAR_EXPRESSION "^usage: kinomtl \\[--model ltx2\\] \\[options\\]\n")
set_tests_properties(runner_no_generate PROPERTIES
  PASS_REGULAR_EXPRESSION "^kinomtl: ltx2 takes options only, not generate\n")
set_tests_properties(runner_no_prompt PROPERTIES
  PASS_REGULAR_EXPRESSION
    "^kinomtl: config error: prompt or text_conditioning is required\n$")
set_tests_properties(runner_decode_tiles_refused PROPERTIES
  PASS_REGULAR_EXPRESSION
    "^kinomtl: LTX conv video decoder: temporal tiles of 32 frames overlapping by 16 put a frame in three tiles[;] use longer tiles or a shorter overlap\n$")
set_tests_properties(runner_missing_reference PROPERTIES
  PASS_REGULAR_EXPRESSION "^kinomtl: HDR reference video does not exist: missing.mp4\n$")
set_tests_properties(runner_missing_sdr_reference_video PROPERTIES
  PASS_REGULAR_EXPRESSION
    "^kinomtl: SDR reference video does not exist: /[^\n]*/missing-guide\\.mp4\n$")
set_tests_properties(runner_sdr_reference_video_needs_prompt PROPERTIES
  PASS_REGULAR_EXPRESSION "^kinomtl: config error: prompt or text_conditioning is required\n$")
set_tests_properties(runner_inspect_option PROPERTIES
  PASS_REGULAR_EXPRESSION "\"options\": \\[\n  {\"name\": \"seed\", [^\n]*}\n\\]}\n$")
set_tests_properties(runner_inspect_unknown PROPERTIES
  PASS_REGULAR_EXPRESSION
    "^kinomtl: config inspect: ltx2 has no option nonesuch\n$")
set_tests_properties(runner_init_refused PROPERTIES
  PASS_REGULAR_EXPRESSION
    "^kinomtl: config init refused: output already exists: \\.; choose another path or remove the existing file\n$")
set_tests_properties(runner_unknown_keys_warn PROPERTIES
  PASS_REGULAR_EXPRESSION
    "Warning: environment: skipped KINOMTL_LTX2_WIDHT, which names no option of ltx2; did you mean KINOMTL_LTX2_WIDTH\\?\n")
set_tests_properties(runner_print_config_generation PROPERTIES
  PASS_REGULAR_EXPRESSION "\n# stage 2: 3 steps, 0.909375, 0.725, 0.421875, 0 \\(distilled-literal\\)\n")
set_tests_properties(runner_print_config_refusal PROPERTIES
  PASS_REGULAR_EXPRESSION
    "\n# A run of this configuration is refused: adain restyles the upscaled latent, and this run's one stage has no upscale")
set_tests_properties(runner_print_config_coherence PROPERTIES
  PASS_REGULAR_EXPRESSION
    "\n# draft coherence: tau 4 on steps 2 to 4 of 4 \\(sigma window 0\\.99:0\\), 9-frame windows, conditions scaled\n# stage 2: 3 steps, [^\n]*\n# refine coherence: off\n")
set_tests_properties(runner_print_config_adapter_steps PROPERTIES
  PASS_REGULAR_EXPRESSION
    "\nadapters = \\[{ path = \"a\\.safetensors\", stage1_strength = 1\\.0, stage2_strength = 0\\.0, stage1_sigma_window = \"0\\.909375:0\" }, { path = \"b\\.safetensors\", stage1_strength = 1\\.0, stage2_strength = 0\\.0, stage1_steps = \\[0\\.0, 0\\.0, 1\\.0, 0\\.5\\] }\\]\n\n# Resolved[^\n]*\n# stage 1: [^\n]*\n# stage 2: [^\n]*\n# adain: [^\n]*\n# adapters\\[0\\]: a\\.safetensors \\(stage 1 at 1 in window 0\\.909375:0, step strengths \\[0, 0, 1, 1\\], stage 2 at 0, step strengths \\[0, 0, 0\\]\\)\n# adapters\\[1\\]: b\\.safetensors \\(stage 1 at 1, step strengths \\[0, 0, 1, 0\\.5\\], stage 2 at 0, step strengths \\[0, 0, 0\\]\\)\n")
set_tests_properties(runner_print_config_stage_adapter_steps PROPERTIES
  PASS_REGULAR_EXPRESSION
    "\n# draft sol25-adapter: sol\\.safetensors \\(stage 1 at 1, step strengths \\[0, 1\\], stage 2 at 0, step strengths \\[0\\]\\)\n# refiner sol25-adapter: sol\\.safetensors \\(stage 1 at 0, step strengths \\[0, 0\\], stage 2 at 1 in window 0\\.909375:0@0\\.8, step strengths \\[0\\.8\\]\\)\n$")
set_tests_properties(runner_print_config_draft_adapter_window_refusal PROPERTIES
  PASS_REGULAR_EXPRESSION
    "\n# A run of this configuration is refused: [^\n]*stage-1 sigma window 0\\.8:0\\.7 holds no level a step it would select starts from \\(stage 1's steps start at 1, 0\\.909375\\)")
set_tests_properties(runner_print_config_refiner_adapter_window_refusal PROPERTIES
  PASS_REGULAR_EXPRESSION
    "\n# A run of this configuration is refused: [^\n]*stage-2 sigma window 0\\.8:0\\.7 holds no level a step it would select starts from \\(stage 2's steps start at 0\\.909375\\)")
set_tests_properties(runner_print_config_adapter_zero_steps PROPERTIES
  PASS_REGULAR_EXPRESSION
    "\n# draft sol25-adapter: sol\\.safetensors \\(stage 1 at 1 in window 0\\.909375:0@0, step strengths \\[0, 0\\]\\)\n# adapters\\[0\\]: off\\.safetensors \\(stage 1 at 1, step strengths \\[0, 0\\]\\)\n# adapters\\[1\\]: skipped\\.safetensors \\(stage 1 at 0, step strengths \\[0, 0\\]\\)\n$")
set_tests_properties(runner_root_help runner_model_help runner_no_generate runner_no_prompt
  runner_decode_tiles_refused runner_missing_reference runner_inspect_option runner_inspect_unknown runner_init_refused runner_unknown_keys_warn
  runner_missing_sdr_reference_video runner_sdr_reference_video_needs_prompt
  runner_print_config_generation runner_print_config_refusal runner_print_config_coherence
  runner_print_config_adapter_steps runner_print_config_stage_adapter_steps
  runner_print_config_draft_adapter_window_refusal runner_print_config_refiner_adapter_window_refusal
  runner_print_config_adapter_zero_steps
  PROPERTIES
  FIXTURES_REQUIRED core_suite TIMEOUT 30 LABELS runner)
