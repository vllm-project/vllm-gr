# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

cmake_minimum_required(VERSION 3.16)
project(vllm_gr_segment_attention LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)

set(vendor_name vllm_gr_segment_attention)
set(ASCEND_COMPUTE_UNIT ascend950)
set(ASCEND_AUTOGEN_PATH "${CMAKE_BINARY_DIR}/autogen")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
set(CATLASS_INCLUDE_DIR "" CACHE PATH "CATLASS include directory for Ascend 950")
if(NOT EXISTS "${CATLASS_INCLUDE_DIR}/catlass/gemm/tile/ascend950/copy_l0c_to_gm.hpp")
    message(FATAL_ERROR "Set CATLASS_INCLUDE_DIR to the Ascend 950 CATLASS include directory")
endif()

find_package(ASC REQUIRED HINTS
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
npu_op_package(${vendor_name} TYPE RUN CONFIG INSTALL_PATH "${CMAKE_BINARY_DIR}")

set(op_host "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set(host_sources
    "${op_host}/segment_aware_ragged_attention_def.cpp"
    "${op_host}/segment_aware_ragged_attention_infershape.cpp"
    "${op_host}/segment_aware_ragged_attention_tiling.cpp")
npu_op_code_gen(SRC ${host_sources} PACKAGE ${vendor_name} OUT_DIR "${ASCEND_AUTOGEN_PATH}")
file(GLOB aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB fallback_sources "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")
set(proto_source "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
set_source_files_properties(${aclnn_sources} ${fallback_sources} "${proto_source}" PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${aclnn_sources})
npu_op_library(cust_op_proto GRAPH ${host_sources} "${proto_source}")
npu_op_library(cust_optiling TILING ${host_sources} ${fallback_sources})
foreach(target cust_opapi cust_optiling cust_op_proto)
    target_compile_options(${target} PRIVATE -fvisibility=hidden)
endforeach()

set(kernel_source "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
npu_op_kernel_options(ascendc_kernels VllmGrSegmentAwareRaggedAttention
    OPTIONS "-I${CATLASS_INCLUDE_DIR}" "-I${kernel_source}" -std=c++17 -DCATLASS_ARCH=3510)
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE VllmGrSegmentAwareRaggedAttention
    KERNEL_FILE vllm_gr_segment_aware_ragged_attention.cpp)
npu_op_kernel_library(ascendc_kernels SRC_BASE "${kernel_source}" TILING_LIBRARY cust_optiling)
npu_op_package_add(${vendor_name} LIBRARY ascendc_kernels cust_optiling cust_opapi cust_op_proto)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(binding
    COMMAND "${CMAKE_COMMAND}" -E env "VLLM_GR_SEGMENT_ATTENTION_AUTOGEN=${ASCEND_AUTOGEN_PATH}"
        "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/build_binding.py" build_ext
        --build-lib "${CMAKE_BINARY_DIR}/binding" --build-temp "${CMAKE_BINARY_DIR}/binding-objects"
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
    VERBATIM)
