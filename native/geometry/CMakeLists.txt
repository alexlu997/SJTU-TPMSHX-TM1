cmake_minimum_required(VERSION 3.31.8)
option(TPMSHX_BUILD_QUALIFICATION "Build the native qualification targets" ON)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(tpmshx_geometry LANGUAGES C CXX)
    enable_testing()
endif()

get_filename_component(TPMSHX_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(TPMSHX_MODEL_INCLUDE_DIR "${TPMSHX_ROOT}/.cache/native-deps/generated"
    CACHE PATH "Generated model coefficient headers")
if(NOT EXISTS "${TPMSHX_MODEL_INCLUDE_DIR}/tpmshx/model_coefficients.hpp")
    message(FATAL_ERROR "Generate model_coefficients.hpp before configuring geometry")
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
endif()

add_library(tpmshx_grid STATIC
    "${TPMSHX_ROOT}/native/geometry/grid.cpp"
    "${TPMSHX_ROOT}/native/geometry/ports.cpp")
target_include_directories(tpmshx_grid PUBLIC "${TPMSHX_ROOT}/native/include")
target_compile_features(tpmshx_grid PUBLIC cxx_std_17)

add_library(tpmshx_xy_fitpack STATIC "${TPMSHX_ROOT}/native/geometry/continuous/xy_fitpack.c")
target_compile_features(tpmshx_xy_fitpack PUBLIC c_std_17)
set_target_properties(tpmshx_xy_fitpack PROPERTIES C_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(tpmshx_xy_fitpack PRIVATE /W4 /WX /fp:strict /utf-8)
else()
    target_compile_options(tpmshx_xy_fitpack PRIVATE -Wall -Wextra -Wpedantic -Werror
        -fno-fast-math -ffp-contract=fast)
endif()

add_library(tpmshx_fields STATIC
    "${TPMSHX_ROOT}/native/geometry/field_continuous.cpp"
    "${TPMSHX_ROOT}/native/geometry/field_lut.cpp"
    "${TPMSHX_ROOT}/native/geometry/field_sigmoid.cpp"
    "${TPMSHX_ROOT}/native/geometry/continuous/tensor_spline.cpp")
target_compile_features(tpmshx_fields PUBLIC cxx_std_17)
target_include_directories(tpmshx_fields PUBLIC "${TPMSHX_ROOT}/native/include")
target_link_libraries(tpmshx_fields PUBLIC tpmshx_xy_fitpack tpmshx_grid)

add_library(tpmshx_geometry STATIC
    "${TPMSHX_ROOT}/native/geometry/geometry.cpp"
    "${TPMSHX_ROOT}/native/geometry/asym_geometry.cpp"
    "${TPMSHX_ROOT}/native/geometry/zones.cpp"
    "${TPMSHX_ROOT}/native/geometry/marching_cubes.cpp")
target_include_directories(tpmshx_geometry PUBLIC "${TPMSHX_ROOT}/native/include"
    PRIVATE "${TPMSHX_MODEL_INCLUDE_DIR}")
target_compile_features(tpmshx_geometry PUBLIC cxx_std_17)
target_link_libraries(tpmshx_geometry PUBLIC tpmshx_grid tpmshx_fields)
set_target_properties(tpmshx_geometry PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

foreach(target IN ITEMS tpmshx_grid tpmshx_fields tpmshx_geometry)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX /EHsc /fp:strict /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror
            -fno-fast-math -ffp-contract=off -fno-builtin-pow -fno-builtin-sin -fno-builtin-cos)
    endif()
endforeach()
set_target_properties(tpmshx_xy_fitpack PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)

# The preparation and solver builds use only the static geometry targets.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()
include("${TPMSHX_ROOT}/native/bindings/nanobind.cmake")
tpmshx_bind_stage(geometry)

if(NOT TPMSHX_BUILD_QUALIFICATION)
    return()
endif()

add_executable(geometry_kernel_smoke "${TPMSHX_ROOT}/tests/cpp/geometry_kernel_smoke.cpp")
target_include_directories(geometry_kernel_smoke PRIVATE "${TPMSHX_MODEL_INCLUDE_DIR}")
target_link_libraries(geometry_kernel_smoke PRIVATE tpmshx_geometry)
set_target_properties(geometry_kernel_smoke PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(geometry_kernel_smoke PRIVATE /W4 /WX /EHsc /fp:strict /utf-8)
else()
    target_compile_options(geometry_kernel_smoke PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
endif()
add_test(NAME geometry_kernel_smoke COMMAND geometry_kernel_smoke)
