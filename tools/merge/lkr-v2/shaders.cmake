# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
# v2's SPIR-V headers (target v2_shaders, list V2_INCS, folder V2_GEN), the table of them (v2_shader_table.inc, read by v2_shaders.cpp)
# and the C++ structs of the push constants (v2_params.h). Needs V2_DIR, LKRL_SRC and V2_GLSLC; included by this folder's
# CMakeLists.txt (command line tools) and app.cmake (the app library).
set(V2_GEN "${CMAKE_CURRENT_BINARY_DIR}/v2_gen")
file(MAKE_DIRECTORY "${V2_GEN}")
set(V2_INCS "")
set(_table "")
set(_code "")
function(v2_compile out src)   # further arguments: defines, include folders
  add_custom_command(OUTPUT "${V2_GEN}/${out}.inc"
      COMMAND "${V2_GLSLC}" --target-env=vulkan1.1 -fshader-stage=compute -O -mfmt=num ${ARGN} -o "${V2_GEN}/${out}.inc" "${src}"
      DEPENDS "${src}" ${V2_GLSL_INCLUDES} VERBATIM)
endfunction()
macro(v2_table name scale half out)
  string(APPEND _code "static const uint32_t k_${out}[] = {\n#include \"${out}.inc\"\n};\n")
  string(APPEND _table "  {\"${name}\", ${scale}, ${half}, k_${out}, sizeof(k_${out})},\n")
  list(APPEND V2_INCS "${V2_GEN}/${out}.inc")
endmacro()

# The tile solver's own passes: NAME | SOURCE | DEFINE | SCALES | half (also built with HF = half-float sample planes, v2q_common.glsl)
set(V2_GLSL_INCLUDES "${V2_DIR}/shaders/v2q_common.glsl" "${V2_DIR}/shaders/v2q_fwd.glsl" "${V2_DIR}/shaders/v2q_tapgrad.glsl")
set(_sources "")
foreach(v
    # start image (learned demosaic), seed average
    "hgf|v2q_hgf|PLAIN|1|-" "hgfq0|v2q_hgfq|MODE=0|1|-" "hgfq4|v2q_hgfq|MODE=4|1|-" "hgfq4x|v2q_hgfq|MODE=5|1|-"
    "seedavg|v2q_seedavg|PLAIN|1,2|half" "mean|v2q_mean|PLAIN|1,2|-" "meand|v2q_mean|COV|1,2|half"
    # camera model: residual and weights per sample, sums back to the image, sample positions
    "data0|v2q_data|VAR=0|1,2|half" "data1|v2q_data|VAR=1|1,2|half" "data2|v2q_data|VAR=2|1,2|half" "data3|v2q_data|VAR=3|1,2|half"
    "datav0|v2q_datav|VAR=0|1,2|half" "datav3|v2q_datav|VAR=3|1,2|half"
    "toimg|v2q_toimg|PLAIN|1,2|-" "datav0t|v2q_datav|VAR=10|1,2|half" "datav2t|v2q_datav|VAR=12|1|half" "datav3t|v2q_datav|VAR=13|1,2|half" "datav4|v2q_datav|VAR=4|1,2|half" "datav4t|v2q_datav|VAR=14|1,2|half"
    "gather|v2q_gather|PLAIN|1,2|half" "gather2|v2q_gather|DUAL|1,2|half" "gatherz|v2q_gather|ZUPD|1,2|half"
    "gather1|v2q_gather1|PLAIN|1|half" "gather1d|v2q_gather1|DUAL|1|half"
    "gatherv|v2q_gatherv|PLAIN|1,2|half" "gatherv2|v2q_gatherv|DUAL|1,2|half" "gatherw|v2q_gatherw|PLAIN|1,2|half" "gatherwt|v2q_gatherw|TALL|2|half" "gatherw2|v2q_gatherw|DUAL|1,2|half"
    "pos|v2q_pos|PLAIN|1,2|-" "posq|v2q_pos|QUADPOS|1,2|-"
    # motion
    "jac|v2q_jac|PLAIN|1,2|half" "flk|v2q_flk|PLAIN|1,2|half" "jact|v2q_jac|TEXZ|2|half" "flkt|v2q_flk|TEXZ|2|half" "data2t|v2q_data|VAR=12|2|half"
    # frame weights
    "gate|v2q_gate|PLAIN|1,2|half" "gateq|v2q_gateq|PLAIN|1,2|half" "cons|v2q_cons|PLAIN|1,2|half" "consq|v2q_consq|PLAIN|1,2|half" "conss|v2q_conss|PLAIN|1,2|half" "gates|v2q_gates|PLAIN|1,2|half"
    "rbox|v2q_rbox|PLAIN|1,2|-" "rboxq|v2q_rboxq|PLAIN|1,2|-"
    # image step, output filter
    "cdv|v2q_cdv|PLAIN|1,2|half" "cdst|v2q_cdst|PLAIN|2|half" "cdvs|v2q_cdv|STATS|2|half" "finv|v2q_finv|PLAIN|1,2|-" "unalias|v2q_unalias|PLAIN|1,2|half" "fin|v2q_fin|PLAIN|1,2|-"
    # image steps after the solve
    "post0|v2q_post|STEP=0|2|half" "post1|v2q_post|STEP=1|1,2|half" "post2|v2q_post|STEP=2|1,2|half" "post3|v2q_post|STEP=3|1,2|half"
    "post4|v2q_post|STEP=4|1,2|half" "post5|v2q_post|STEP=5|1,2|half" "post6|v2q_post|STEP=6|1,2|half" "post7|v2q_post|STEP=7|1,2|half"
    "post8|v2q_post|STEP=8|1,2|half" "post9|v2q_post|STEP=9|1,2|half" "post10|v2q_post|STEP=10|1,2|half" "post11|v2q_post|STEP=11|1,2|half"
    # floors and finish
    "post12|v2q_post|STEP=12|2|-" "post13|v2q_post|STEP=13|1,2|-" "post14|v2q_post|STEP=14|1,2|-" "post15|v2q_post|STEP=15|1,2|-" "post16|v2q_post|STEP=16|1,2|-"
    "post17|v2q_post|STEP=17|1,2|-" "post18|v2q_post|STEP=18|1,2|-" "post19|v2q_post|STEP=19|1,2|-" "post20|v2q_post|STEP=20|1,2|-"
    "look0|v2q_look|PART=0|1,2|-" "look1|v2q_look|PART=1|1,2|-" "look2|v2q_look|PART=2|1,2|-")
  string(REPLACE "|" ";" _v "${v}")
  list(GET _v 0 _n)
  list(GET _v 1 _src)
  list(GET _v 2 _def)
  list(GET _v 3 _scales)
  list(GET _v 4 _half)
  string(REPLACE "," ";" _scales "${_scales}")
  list(APPEND _sources "${V2_DIR}/shaders/${_src}.comp")
  foreach(sc ${_scales})
    # Full floats where a half-float twin exists: this one also serves drivers that refuse half floats, and the Adreno 650 (Note20 Ultra)
    # computes `mediump` wrong (cdvs: no blue left at 2x). So no mediump in it.
    set(_full "")
    if(_half STREQUAL "half")
      set(_full "-Dmediump=")
    endif()
    v2_compile(v2q_${_n}_s${sc} "${V2_DIR}/shaders/${_src}.comp" ${_full} -DS=${sc} -D${_def} -I "${V2_DIR}/shaders")
    v2_table(${_n} ${sc} false v2q_${_n}_s${sc})
    if(_half STREQUAL "half")
      v2_compile(v2q_${_n}h_s${sc} "${V2_DIR}/shaders/${_src}.comp" -DS=${sc} -D${_def} -DHF -I "${V2_DIR}/shaders")
      v2_table(${_n} ${sc} true v2q_${_n}h_s${sc})
    endif()
  endforeach()
endforeach()
# v2's copy of Lite's finish shader
set(V2_GLSL_INCLUDES "")
list(APPEND _sources "${V2_DIR}/shaders/v2_fin.comp")
v2_compile(v2_fin "${V2_DIR}/shaders/v2_fin.comp")
v2_table(finish 0 false v2_fin)
# Lite's line / saw-tooth passes on v2's output (unchanged sources, Lite's push constants)
set(V2_GLSL_INCLUDES "${LKRL_SRC}/shaders/lite_common.glsl")
foreach(sh le_tensor le_blur le_apply dln_apply axn_apply gcf_apply)
  v2_compile(lite_${sh} "${LKRL_SRC}/shaders/${sh}.comp" -I "${LKRL_SRC}/shaders")
  v2_table(${sh} 0 false lite_${sh})
endforeach()
file(CONFIGURE OUTPUT "${V2_GEN}/v2_shader_table.inc" CONTENT "// Generated by shaders.cmake: do not edit.\n@_code@static const ShaderCode kTable[] = {   // name, scale (0 = any), half floats, code, bytes\n@_table@};\n" @ONLY)

# push constants as C++ structs
list(REMOVE_DUPLICATES _sources)
string(REPLACE ";" "$<SEMICOLON>" _sources_arg "${_sources}")
add_custom_command(OUTPUT "${V2_GEN}/v2_params.h"
    COMMAND "${CMAKE_COMMAND}" "-DOUT=${V2_GEN}/v2_params.h" "-DSHADERS=${_sources_arg}" -P "${V2_DIR}/params.cmake"
    DEPENDS ${_sources} "${V2_DIR}/params.cmake" VERBATIM)
list(APPEND V2_INCS "${V2_GEN}/v2_params.h")

# the first operator prototypes, only for v2_adjoint_check (V2_PROTOTYPES)
if(V2_PROTOTYPES)
  set(V2_GLSL_INCLUDES "${V2_DIR}/shaders/v2_common.glsl")
  foreach(sh v2_resid v2_adj_gather v2_adj_gather4 v2_adj_scatter v2_fix2f v2_jac)
    foreach(sc 1 2)
      v2_compile(${sh}_s${sc} "${V2_DIR}/shaders/${sh}.comp" -DS=${sc} -I "${V2_DIR}/shaders")
      list(APPEND V2_INCS "${V2_GEN}/${sh}_s${sc}.inc")
    endforeach()
  endforeach()
endif()
add_custom_target(v2_shaders DEPENDS ${V2_INCS})
