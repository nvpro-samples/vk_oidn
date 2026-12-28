# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.21)

# MSVC debug information format selected with MSVC_DEBUG_INFORMATION_FORMAT (CMake 3.25+)
if(POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
endif()

project(vk_oidn VERSION 0.3.1 LANGUAGES CXX)

option(VK_OIDN_EMBED_WEIGHTS "Embed the packed weights from the weights folder in the library" ON)
option(VK_OIDN_BUILD_TESTS "Build the vk_oidn tests" ${PROJECT_IS_TOP_LEVEL})
option(VK_OIDN_INSTALL "Generate the install rules (SDK package)" ${PROJECT_IS_TOP_LEVEL})

# Install into _install by default, like the other nvpro-samples (and their CI artifacts)
if(PROJECT_IS_TOP_LEVEL AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${PROJECT_SOURCE_DIR}/_install" CACHE PATH "Install path" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Vulkan headers (the loader is not linked: the application provides vkGet*ProcAddr)
find_package(Vulkan REQUIRED OPTIONAL_COMPONENTS glslangValidator)

# Slang compiler for the shaders (from the Vulkan SDK by default)
find_program(VK_OIDN_SLANGC slangc
  HINTS $ENV{VULKAN_SDK}/Bin $ENV{VULKAN_SDK}/bin
  DOC "Path to the Slang compiler")
if(NOT VK_OIDN_SLANGC)
  message(FATAL_ERROR "slangc not found, please install the Vulkan SDK or set VK_OIDN_SLANGC")
endif()

# The kernels need a recent Slang compiler (-denorm-mode-fp16). Older versions, such as the slangc
# of some Linux distribution packages, do not have it. The version string is not reliable across
# packages, so the option itself is checked.
execute_process(COMMAND ${VK_OIDN_SLANGC} -h OUTPUT_VARIABLE slangc_help ERROR_VARIABLE slangc_help)
if(NOT slangc_help MATCHES "denorm-mode-fp16")
  message(FATAL_ERROR "vk_oidn: ${VK_OIDN_SLANGC} is too old (no -denorm-mode-fp16 option). "
                      "Install a recent Vulkan SDK (tested with 1.4.363, Slang 2026.17) and set VULKAN_SDK, "
                      "or set VK_OIDN_SLANGC to a recent slangc (https://github.com/shader-slang/slang/releases)")
endif()
execute_process(COMMAND ${VK_OIDN_SLANGC} -version OUTPUT_VARIABLE slangc_version ERROR_VARIABLE slangc_version
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE)
message(STATUS "vk_oidn: using Slang compiler ${VK_OIDN_SLANGC} (${slangc_version})")

add_library(vk_oidn STATIC
  include/vk_oidn/vk_oidn.h
  src/context.cpp
  src/context.h
  src/debug_tensors.h
  src/denoiser.cpp
  src/denoiser_common.cpp
  src/denoiser_common.h
  src/kernel_params.h
  src/kpunet_weights.h
  src/viewport_denoiser.cpp
  src/vk_oidn.cpp
  src/vulkan_funcs.h
  src/weights.cpp
  src/weights.h
  src/weights_format.h
)
add_library(vk_oidn::vk_oidn ALIAS vk_oidn)

target_include_directories(vk_oidn PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_include_directories(vk_oidn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(vk_oidn PUBLIC Vulkan::Headers PRIVATE Threads::Threads) # the shaders are compiled in parallel
target_compile_definitions(vk_oidn PRIVATE VK_NO_PROTOTYPES) # functions are loaded at runtime
# Debug library named vk_oidnd so both configurations can be installed side by side; PIC so the
# static library can be linked into shared libraries
set_target_properties(vk_oidn PROPERTIES DEBUG_POSTFIX d POSITION_INDEPENDENT_CODE ON)
# MSVC: debug information embedded in the objects of the static library (/Z7) instead of a separate
# PDB, so the Debug library of the SDK package is self-contained (no LNK4099 warning, and the
# debugger can step into vk_oidn)
set_target_properties(vk_oidn PROPERTIES MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")

# The version in the header must match the project version
file(STRINGS include/vk_oidn/vk_oidn.h version_lines REGEX "#define VK_OIDN_VERSION_(MAJOR|MINOR|PATCH) ")
string(REGEX REPLACE "[^;]*MAJOR ([0-9]+)[^;]*;[^;]*MINOR ([0-9]+)[^;]*;[^;]*PATCH ([0-9]+).*" "\\1.\\2.\\3" header_version "${version_lines}")
if(NOT header_version VERSION_EQUAL PROJECT_VERSION)
  message(FATAL_ERROR "vk_oidn: version ${header_version} in vk_oidn.h does not match the project version ${PROJECT_VERSION}")
endif()
if(MSVC)
  target_compile_definitions(vk_oidn PRIVATE _CRT_SECURE_NO_WARNINGS) # getenv() for the debug variables
endif()

# Kernels: <name>|<entry point>|<comma-separated defines>, from shaders/kpunet.slang if the name begins
# with kp_ (viewport filters), shaders/kptemporal.slang if it begins with kt_, shaders/kpblock.slang if it begins with
# kb_, otherwise from shaders/vk_oidn.slang
# Each kernel is compiled with float controls (FP16 round-to-nearest-even and denormal
# preservation) and without them (suffix "_nofc") for devices which do not support them.
set(VK_OIDN_SHADERS
  ${CMAKE_CURRENT_SOURCE_DIR}/shaders/common.slang
  ${CMAKE_CURRENT_SOURCE_DIR}/shaders/kpblock.slang
  ${CMAKE_CURRENT_SOURCE_DIR}/shaders/kptemporal.slang
  ${CMAKE_CURRENT_SOURCE_DIR}/shaders/kpunet.slang
  ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vk_oidn.slang)
set(VK_OIDN_KERNELS
  "input_process|inputProcess|"
  "input_process_image|inputProcess|IMAGE_IO"
  "output_process|outputProcess|"
  "output_process_image|outputProcess|IMAGE_IO"
  "image_copy|imageCopy|"
  "autoexposure_downsample|autoexposureDownsample|"
  "autoexposure_downsample_image|autoexposureDownsample|IMAGE_IO"
  "autoexposure_reduce|autoexposureReduce|"
  "autoexposure_reduce_final|autoexposureReduceFinal|"
  "exposure_copy_image|exposureCopy|IMAGE_IO"
  "conv_simple|convSimple|"
  "conv_coopmat_mx2_nf2|convCoopMat|MX=2,N_FRAGS=2"
  "conv_coopmat_mx2_nf1|convCoopMat|MX=2,N_FRAGS=1"
  "conv_coopmat_mx2_nf2_f16acc|convCoopMat|MX=2,N_FRAGS=2,ACC_F16"
  "conv_coopmat_mx2_nf1_f16acc|convCoopMat|MX=2,N_FRAGS=1,ACC_F16"
  "conv_coopmat_up_nf2|convCoopMatUp|MX=2,N_FRAGS=2"
  "conv_coopmat_up_nf1|convCoopMatUp|MX=2,N_FRAGS=1"
  "conv_coopmat_up_nf2_f16acc|convCoopMatUp|MX=2,N_FRAGS=2,ACC_F16"
  "conv_coopmat_up_nf1_f16acc|convCoopMatUp|MX=2,N_FRAGS=1,ACC_F16"
  "kp_embed|kpEmbed|"
  "kp_embed_simple|kpEmbedSimple|"
  "kp_conv|kpConv|"
  "kp_conv_n64|kpConv|CONV_NG=2"
  "kp_conv_n128|kpConv|CONV_NG=4"
  "kp_conv_simple|kpConvSimple|"
  "kp_conv_upadd|kpConv|UPADD"
  "kp_conv_upadd_n64|kpConv|UPADD,CONV_NG=2"
  "kp_conv_upadd_n128|kpConv|UPADD,CONV_NG=4"
  "kp_conv_upadd_simple|kpConvSimple|UPADD"
  "kp_mlp|kpMlp|"
  "kp_mlp_both|kpMlp|MLP_BOTH"
  "kp_mlp_simple|kpMlpSimple|"
  "kp_color|kpColor|"
  "kp_color_image|kpColor|IMAGE_IO"
  "kp_downsample|kpDownsample|"
  "kp_filter|kpFilter|"
  "kp_filter_image|kpFilter|IMAGE_IO"
  "kp_filter3|kpFilter|FILTER_K=3"
  "kp_filter3_image|kpFilter|FILTER_K=3,IMAGE_IO"
  "kt_guide|ktGuide|"
  "kt_guide_image|ktGuide|IMAGE_IO"
  "kt_embed|ktEmbed|"
  "kt_embed_image|ktEmbed|IMAGE_IO"
  "kt_embed_direct|ktEmbedDirect|"
  "kt_embed_direct_image|ktEmbedDirect|IMAGE_IO"
  "kt_embed_direct_spatial|ktEmbedDirect|SPATIAL"
  "kt_embed_simple|ktEmbedSimple|"
  "kt_embed_simple_image|ktEmbedSimple|IMAGE_IO"
  "kt_color|ktColor|"
  "kt_color_image|ktColor|IMAGE_IO"
)

# Whole blocks of the network (shaders/kpblock.slang): kb_<input channels>_<channels>[_<options>]
foreach(block
    "128_96_expd_proj_pool" "96_96_expd_proj_pool" "96_128_expd_proj_pool" "128_128_expd_proj_pool" "128_192"
    # Temporal filter
    "192_128_fe64_planar" "128_96_up_expd_proj_fe64_planar" "96_96_up_expd_proj_fe64_planar"
    "96_128_up_expd_proj_fe64_planar" "128_128_up_expd_fe128_planar"
    # Spatial filter
    "192_128_fe128" "128_96_up_expd_proj_fe128" "96_96_up_expd_proj_fe128" "96_128_up_expd_proj_fe128" "128_128_up_expd_fe128")
  string(REGEX MATCH "^([0-9]+)_([0-9]+)" _ ${block})
  set(defines "KB_K=${CMAKE_MATCH_1},KB_C=${CMAKE_MATCH_2}")
  foreach(option expd:KB_EXPAND proj:KB_PROJECT pool:KB_POOL)
    string(REPLACE ":" ";" option ${option})
    list(GET option 0 suffix)
    list(GET option 1 define)
    if(block MATCHES "_${suffix}")
      string(APPEND defines ",${define}=1")
    else()
      string(APPEND defines ",${define}=0")
    endif()
  endforeach()
  if(block MATCHES "_fe([0-9]+)")
    string(APPEND defines ",KB_FE=${CMAKE_MATCH_1}")
  else()
    string(APPEND defines ",KB_FE=0")
  endif()
  if(block MATCHES "_up")
    string(APPEND defines ",UPADD=1")
  endif()
  if(block MATCHES "_planar")
    string(APPEND defines ",KB_PLANAR=1")
  endif()
  list(APPEND VK_OIDN_KERNELS "kb_${block}|kpBlock|${defines}")
endforeach()
list(APPEND VK_OIDN_KERNELS "kb_layout|kpLayout|KB_K=32,KB_C=32,KB_EXPAND=0,KB_PROJECT=0,KB_POOL=0,KB_FE=0")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(VK_OIDN_SPV_DIR ${CMAKE_CURRENT_BINARY_DIR}/spv)
set(VK_OIDN_SPV_FILES)
foreach(kernel ${VK_OIDN_KERNELS})
  string(REPLACE "|" ";" kernel_parts "${kernel}")
  list(GET kernel_parts 0 kernel_name)
  list(GET kernel_parts 1 kernel_entry)
  list(GET kernel_parts 2 kernel_defines)
  if(kernel_name MATCHES "^kp_")
    set(kernel_shader ${CMAKE_CURRENT_SOURCE_DIR}/shaders/kpunet.slang)
  elseif(kernel_name MATCHES "^kb_")
    set(kernel_shader ${CMAKE_CURRENT_SOURCE_DIR}/shaders/kpblock.slang)
  elseif(kernel_name MATCHES "^kt_")
    set(kernel_shader ${CMAKE_CURRENT_SOURCE_DIR}/shaders/kptemporal.slang)
  else()
    set(kernel_shader ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vk_oidn.slang)
  endif()

  set(define_args)
  if(kernel_defines)
    string(REPLACE "," ";" kernel_defines "${kernel_defines}")
    foreach(def ${kernel_defines})
      list(APPEND define_args "-D${def}")
    endforeach()
  endif()

  set(spv ${VK_OIDN_SPV_DIR}/${kernel_name}.spv)
  set(spv_nofc ${VK_OIDN_SPV_DIR}/${kernel_name}_nofc.spv)
  set(spv_tmp ${VK_OIDN_SPV_DIR}/${kernel_name}_tmp.spv)
  set(slangc_args -target spirv -profile spirv_1_5 -O1 -warnings-disable 41012 -default-image-format-unknown -entry ${kernel_entry} ${define_args})
  if(kernel_name MATCHES "^k[bpt]_")
    # Keeps the rounding of the reference (slangc ignores 'precise' in the source): the quantized layers are identical
    list(APPEND slangc_args -fp-mode precise)
  endif()
  add_custom_command(
    OUTPUT ${spv} ${spv_nofc}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${VK_OIDN_SPV_DIR}
    COMMAND ${VK_OIDN_SLANGC} ${kernel_shader} ${slangc_args} -denorm-mode-fp16 preserve -o ${spv_tmp}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/spirv_float_controls.py ${spv_tmp} ${spv}
    COMMAND ${CMAKE_COMMAND} -E remove ${spv_tmp}
    COMMAND ${VK_OIDN_SLANGC} ${kernel_shader} ${slangc_args} -o ${spv_nofc}
    DEPENDS ${VK_OIDN_SHADERS} ${CMAKE_CURRENT_SOURCE_DIR}/tools/spirv_float_controls.py
    COMMENT "vk_oidn: compiling kernel ${kernel_name}"
    VERBATIM
  )
  list(APPEND VK_OIDN_SPV_FILES ${spv} ${spv_nofc})
endforeach()

# Experimental kernels written in GLSL (VK_NV_cooperative_matrix2), compiled with glslang
if(Vulkan_GLSLANG_VALIDATOR_EXECUTABLE)
  set(cm2_src ${CMAKE_CURRENT_SOURCE_DIR}/shaders/experimental/conv_cm2.comp)
  foreach(variant "conv_cm2|" "conv_cm2_nofc|-DOIDN_NO_FLOAT_CONTROLS")
    string(REPLACE "|" ";" variant_parts "${variant}")
    list(GET variant_parts 0 kernel_name)
    list(LENGTH variant_parts num_parts)
    set(define_args)
    if(num_parts GREATER 1)
      list(GET variant_parts 1 define_args)
    endif()
    set(spv ${VK_OIDN_SPV_DIR}/${kernel_name}.spv)
    add_custom_command(
      OUTPUT ${spv}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${VK_OIDN_SPV_DIR}
      COMMAND ${Vulkan_GLSLANG_VALIDATOR_EXECUTABLE} -V --target-env vulkan1.3 --quiet ${define_args} -o ${spv} ${cm2_src}
      DEPENDS ${cm2_src}
      COMMENT "vk_oidn: compiling experimental kernel ${kernel_name}"
      VERBATIM
    )
    list(APPEND VK_OIDN_SPV_FILES ${spv})
  endforeach()
  target_sources(vk_oidn PRIVATE ${cm2_src})
endif()

set(VK_OIDN_KERNELS_CPP ${CMAKE_CURRENT_BINARY_DIR}/generated/kernels_embedded.cpp)
add_custom_command(
  OUTPUT ${VK_OIDN_KERNELS_CPP}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_files.py
          -o ${VK_OIDN_KERNELS_CPP} -n getEmbeddedKernel ${VK_OIDN_SPV_FILES}
  DEPENDS ${VK_OIDN_SPV_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_files.py
  COMMENT "vk_oidn: embedding kernels"
  VERBATIM
)
target_sources(vk_oidn PRIVATE ${VK_OIDN_KERNELS_CPP} src/kernels.h ${VK_OIDN_SHADERS})
source_group("Shaders" FILES ${VK_OIDN_SHADERS})

# Embedded weights
file(GLOB VK_OIDN_WEIGHT_FILES ${CMAKE_CURRENT_SOURCE_DIR}/weights/*.vkoidnw)
foreach(file ${VK_OIDN_WEIGHT_FILES})
  file(SIZE ${file} size)
  if(size LESS 1024) # pointer file of Git LFS
    if(DEFINED ENV{GITLAB_CI}) # the runner may not have Git LFS: check at least that the code compiles
      message(WARNING "vk_oidn: ${file} has not been downloaded (Git LFS). The library is built WITHOUT it.")
      list(REMOVE_ITEM VK_OIDN_WEIGHT_FILES ${file})
    else()
      message(FATAL_ERROR "vk_oidn: ${file} has not been downloaded. Run: git lfs pull")
    endif()
  endif()
endforeach()
if(VK_OIDN_EMBED_WEIGHTS)
  set(VK_OIDN_EMBEDDED_WEIGHTS_CPP ${CMAKE_CURRENT_BINARY_DIR}/generated/weights_embedded.cpp)
  add_custom_command(
    OUTPUT ${VK_OIDN_EMBEDDED_WEIGHTS_CPP}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_files.py
            -o ${VK_OIDN_EMBEDDED_WEIGHTS_CPP} -n getEmbeddedWeightsFile ${VK_OIDN_WEIGHT_FILES}
    DEPENDS ${VK_OIDN_WEIGHT_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_files.py
    COMMENT "vk_oidn: embedding weights"
    VERBATIM
  )
  target_sources(vk_oidn PRIVATE ${VK_OIDN_EMBEDDED_WEIGHTS_CPP})
  target_compile_definitions(vk_oidn PRIVATE VK_OIDN_EMBEDDED_WEIGHTS)
  list(LENGTH VK_OIDN_WEIGHT_FILES VK_OIDN_NUM_WEIGHT_FILES)
  message(STATUS "vk_oidn: embedding ${VK_OIDN_NUM_WEIGHT_FILES} weight files")
endif()

# Tests
if(VK_OIDN_BUILD_TESTS)
  enable_testing()

  add_executable(vk_oidn_weights_test tests/weights_test.cpp)
  target_link_libraries(vk_oidn_weights_test PRIVATE vk_oidn)
  target_include_directories(vk_oidn_weights_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME weights COMMAND vk_oidn_weights_test ${VK_OIDN_WEIGHT_FILES})

  foreach(test denoise_test sequence_test api_test)
    add_executable(vk_oidn_${test} tests/${test}.cpp tests/test_common.h)
    target_link_libraries(vk_oidn_${test} PRIVATE vk_oidn Vulkan::Vulkan)
    target_include_directories(vk_oidn_${test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src) # debug_tensors.h
  endforeach()
endif()

# Install rules: the SDK package (headers, static libraries with the embedded kernels and weights,
# CMake package configuration). Consumers use find_package(vk_oidn CONFIG) and vk_oidn::vk_oidn.
if(VK_OIDN_INSTALL)
  include(CMakePackageConfigHelpers)
  set(config_dir lib/cmake/vk_oidn)
  install(TARGETS vk_oidn EXPORT vk_oidnTargets ARCHIVE DESTINATION lib)
  install(FILES include/vk_oidn/vk_oidn.h DESTINATION include/vk_oidn)
  install(EXPORT vk_oidnTargets NAMESPACE vk_oidn:: DESTINATION ${config_dir})
  configure_package_config_file(cmake/vk_oidnConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/vk_oidnConfig.cmake INSTALL_DESTINATION ${config_dir})
  # 0.x versions may change the API in minor versions
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/vk_oidnConfigVersion.cmake
    COMPATIBILITY SameMinorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/vk_oidnConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/vk_oidnConfigVersion.cmake DESTINATION ${config_dir})
  install(FILES LICENSE NOTICE README.md DESTINATION .)
endif()
