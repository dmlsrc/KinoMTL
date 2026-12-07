kinomtl_add_tests(
  LIBS kinomtl_engine
  LABELS engine media
  TESTS audio_reader exr_file hdr_frames m4a_writer png_sequence remux video_probe video_reader
        video_writer wav_writer)
