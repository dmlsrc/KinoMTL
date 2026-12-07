kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine ltx2
  TESTS adain_gauge anchored_adain adapter_placement adapter_runtime audio_decoder audio_encoder chunks conditioning conv_video_decoder
        conv_video_encoder decoded_audio denoise diffusion_video_decoder duration_head frame_writer generate generate_text_to_audio
        gemma_model generate_from_folder generate_refiner hdr_recipe latent_adain latents layer_tap model_files output_head prompt prompt_weights
        refiner_files rope_grid spatial_upscaler stations streamed_bind text_encoder timestep transformer
        transformer_files transformer_weights
        vocoder)
add_subdirectory(kernels)
