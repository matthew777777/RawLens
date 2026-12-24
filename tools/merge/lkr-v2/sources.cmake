# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
# v2's host sources without the hook (V2_HOST): the app library, the command line tools and v2_tile build the same list.
set(V2_HOST "")
foreach(f v2_config v2_debug v2_dualgreen v2_model v2_pipeline v2_seed v2_shaders v2_state
          nodes/bracket_check nodes/camera_model nodes/clip_floor nodes/contrast nodes/fine_align nodes/fine_pattern nodes/frame_check
          nodes/grain nodes/image_step nodes/motion_step nodes/output_passes nodes/post_chain nodes/reference_check nodes/ring_floor nodes/safety
          nodes/seed_average nodes/shrink nodes/start_image nodes/top_cut nodes/weights_out)
  list(APPEND V2_HOST "${V2_DIR}/host/${f}.cpp")
endforeach()
# The finish is a copy of Lite code: same float rules as lkrl_core, so the output stays bit-identical
foreach(f finish few_frames colour_check lost_chroma look look_cpu dering bracket_edges)
  list(APPEND V2_HOST "${V2_DIR}/host/finish/${f}.cpp")
  set_source_files_properties("${V2_DIR}/host/finish/${f}.cpp" PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-fno-fast-math")
endforeach()
