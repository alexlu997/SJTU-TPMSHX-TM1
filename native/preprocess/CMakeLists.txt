cmake_minimum_required(VERSION 3.31.8)
option(TPMSHX_BUILD_QUALIFICATION "Build the native qualification targets" ON)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(tpmshx_preparation LANGUAGES C CXX)
    enable_testing()
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
endif()

get_filename_component(TPMSHX_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(TPMSHX_NATIVE_DEPS_ROOT "${TPMSHX_ROOT}/.cache/native-deps" CACHE PATH "Locked dependency cache")
set(TPMSHX_COOLPROP_LIBRARY "" CACHE FILEPATH "Previously built CoolProp 8.0.0 static library")
set(TPMSHX_MODEL_INCLUDE_DIR "${TPMSHX_NATIVE_DEPS_ROOT}/generated" CACHE PATH "Generated model coefficient headers")
if(NOT EXISTS "${TPMSHX_MODEL_INCLUDE_DIR}/tpmshx/preparation_df_data.hpp")
    message(FATAL_ERROR "Generate preparation_df_data.hpp before configuring preparation")
endif()
if(NOT TARGET tpmshx_geometry)
    add_subdirectory("${TPMSHX_ROOT}/native/geometry" geometry)
endif()
include("${TPMSHX_ROOT}/engineering/native_build/cmake/models.cmake")
# Use the property kernels' floating-point options for the preparation adapter.
target_sources(tpmshx_models PRIVATE "${TPMSHX_ROOT}/native/preprocess/preparation_property_points.cpp")

add_library(tpmshx_preparation STATIC "${TPMSHX_ROOT}/native/preprocess/preparation_flow.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_properties.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_df.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_df_corrections.cpp"
    "${TPMSHX_ROOT}/native/numerics/df_summary.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_df_projection.cpp"
    "${TPMSHX_ROOT}/native/preprocess/scalar_cache.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_case.cpp")
target_include_directories(tpmshx_preparation PUBLIC "${TPMSHX_ROOT}/native/include")
target_link_libraries(tpmshx_preparation PUBLIC tpmshx_geometry tpmshx_models)

set(TPMSHX_PREPARATION_C_SOURCES "${TPMSHX_ROOT}/native/preprocess/preparation_c_api.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_case_c_api.cpp"
    "${TPMSHX_ROOT}/native/preprocess/quick_design_prepare_v2.cpp")
add_library(tpmshx_preparation_c STATIC ${TPMSHX_PREPARATION_C_SOURCES})
add_library(tpmshx_preparation_entries OBJECT ${TPMSHX_PREPARATION_C_SOURCES})
target_compile_definitions(tpmshx_preparation_entries PRIVATE TPMSHX_PREPARATION_BUILD_SHARED)
foreach(target IN ITEMS tpmshx_preparation_c tpmshx_preparation_entries)
    target_link_libraries(${target} PUBLIC tpmshx_preparation)
endforeach()
foreach(target IN ITEMS tpmshx_preparation tpmshx_preparation_c tpmshx_preparation_entries)
    target_compile_features(${target} PUBLIC cxx_std_17)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES WINDOWS_EXPORT_ALL_SYMBOLS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX /EHsc /fp:strict /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror
            -fno-fast-math -ffp-contract=off -fno-builtin-pow -fno-builtin-sin -fno-builtin-cos)
    endif()
endforeach()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    include("${TPMSHX_ROOT}/native/bindings/nanobind.cmake")
    tpmshx_bind_stage(preparation)
    target_sources(_tm1_preparation PRIVATE
        "${TPMSHX_ROOT}/native/bindings/preparation_flow.cpp"
        "${TPMSHX_ROOT}/native/bindings/preparation_properties.cpp"
        "${TPMSHX_ROOT}/native/bindings/preparation_df.cpp"
        "${TPMSHX_ROOT}/native/bindings/preparation_inlet_lut.cpp")
    target_include_directories(_tm1_preparation PRIVATE "${TPMSHX_ROOT}/native/preprocess")
endif()

if(NOT TPMSHX_BUILD_QUALIFICATION)
    return()
endif()

add_executable(preparation_kernel_smoke "${TPMSHX_ROOT}/tests/cpp/preparation_kernel_smoke.cpp")
target_include_directories(preparation_kernel_smoke PRIVATE "${TPMSHX_ROOT}/native/preprocess" "${TPMSHX_MODEL_INCLUDE_DIR}")
target_link_libraries(preparation_kernel_smoke PRIVATE tpmshx_preparation)
target_compile_features(preparation_kernel_smoke PRIVATE cxx_std_17)
set_target_properties(preparation_kernel_smoke PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(preparation_kernel_smoke PRIVATE /W4 /WX /EHsc /fp:strict /utf-8)
else()
    target_compile_options(preparation_kernel_smoke PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
endif()
add_test(NAME preparation_kernel_smoke COMMAND preparation_kernel_smoke)

foreach(smoke IN ITEMS preparation_case_c preparation_case_3d_c quick_prepare_c)
    add_executable(${smoke}_static "${TPMSHX_ROOT}/tests/cpp/${smoke}_smoke.cpp")
    target_include_directories(${smoke}_static PRIVATE "${TPMSHX_ROOT}/native/preprocess")
    target_link_libraries(${smoke}_static PRIVATE tpmshx_preparation_c)
    target_compile_features(${smoke}_static PRIVATE cxx_std_17)
    set_target_properties(${smoke}_static PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${smoke}_static PRIVATE /W4 /WX /EHsc /fp:strict /utf-8)
    else()
        target_compile_options(${smoke}_static PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
    endif()
    add_test(NAME ${smoke}_static COMMAND ${smoke}_static)
endforeach()
