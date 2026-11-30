cmake_minimum_required(VERSION 3.31.8)
project(tpmshx_result LANGUAGES C CXX)
option(TPMSHX_BUILD_QUALIFICATION "Build the native qualification targets" ON)
enable_testing()

get_filename_component(TPMSHX_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")

add_library(tpmshx_result STATIC
    "${TPMSHX_ROOT}/native/numerics/recorded_report.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_core.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_arithmetic.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_metrics.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_balance.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_checks.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_stage.cpp")
target_include_directories(tpmshx_result PUBLIC "${TPMSHX_ROOT}/native/include")
target_compile_features(tpmshx_result PUBLIC cxx_std_17)
set_target_properties(tpmshx_result PROPERTIES CXX_EXTENSIONS OFF C_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden C_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES WINDOWS_EXPORT_ALL_SYMBOLS OFF)
if(MSVC)
    target_compile_options(tpmshx_result PRIVATE /W4 /WX /EHsc /fp:strict /utf-8)
else()
    target_compile_options(tpmshx_result PRIVATE -Wall -Wextra -Wpedantic -Werror
        -fno-fast-math -ffp-contract=off -fno-builtin-pow)
endif()

include("${TPMSHX_ROOT}/native/bindings/nanobind.cmake")
tpmshx_bind_stage(result)

if(NOT TPMSHX_BUILD_QUALIFICATION)
    return()
endif()

add_library(result_evidence_bridge SHARED "${TPMSHX_ROOT}/tests/python/native/result_evidence_bridge.cpp")
target_link_libraries(result_evidence_bridge PRIVATE tpmshx_result)

add_executable(result_kernel_smoke "${TPMSHX_ROOT}/tests/cpp/result_smoke.cpp")
target_link_libraries(result_kernel_smoke PRIVATE tpmshx_result)
target_compile_features(result_kernel_smoke PRIVATE cxx_std_17)
add_test(NAME result_kernel_smoke COMMAND result_kernel_smoke)

add_executable(result_stage_smoke "${TPMSHX_ROOT}/tests/cpp/result_stage_smoke.cpp")
target_link_libraries(result_stage_smoke PRIVATE tpmshx_result)
target_compile_features(result_stage_smoke PRIVATE cxx_std_17)
add_test(NAME result_stage_smoke COMMAND result_stage_smoke)
