cmake_minimum_required(VERSION 3.31.8)
project(tpmshx_dependency_pilot LANGUAGES C CXX)

# Offline only. Downloading is a separate, explicit build-script operation.
get_filename_component(TPMSHX_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(TPMSHX_NATIVE_DEPS_ROOT "${TPMSHX_ROOT}/.cache/native-deps" CACHE PATH "Locked dependency cache")
set(TPMSHX_COOLPROP_LIBRARY "" CACHE FILEPATH "Previously built CoolProp 8.0.0 static library")
set(TPMSHX_MODEL_INCLUDE_DIR "${TPMSHX_NATIVE_DEPS_ROOT}/generated" CACHE PATH "Generated model coefficient headers")
set(CP_SOURCE "${TPMSHX_NATIVE_DEPS_ROOT}/src/CoolProp-8.0.0")
set(SUPERLU_SOURCE "${TPMSHX_NATIVE_DEPS_ROOT}/src/superlu-7.0.1")
foreach(required IN ITEMS "${TPMSHX_COOLPROP_LIBRARY}" "${CP_SOURCE}/include/AbstractState.h"
        "${TPMSHX_MODEL_INCLUDE_DIR}/tpmshx/model_coefficients.hpp"
        "${SUPERLU_SOURCE}/SRC/slu_ddefs.h")
    if(NOT EXISTS "${required}")
        message(FATAL_ERROR "Missing locked dependency: ${required}; run the explicit fetch/build script")
    endif()
endforeach()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")

add_subdirectory("${TPMSHX_ROOT}/native/geometry" geometry)

include("${TPMSHX_ROOT}/engineering/native_build/cmake/models.cmake")

include("${CMAKE_CURRENT_LIST_DIR}/linalg/superlu-lu-only.cmake")

# EOS-free finite-volume rows, sweeps and physical energy ledgers. Consumers
# link this owner directly; do not obtain shared rows through the EOS driver.
add_library(tpmshx_energy STATIC "${TPMSHX_ROOT}/native/solver/thermal/conservative_energy.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/enthalpy_sweeps.cpp")
target_include_directories(tpmshx_energy PUBLIC "${TPMSHX_ROOT}/native/include" "${TPMSHX_ROOT}/native/solver")
target_link_libraries(tpmshx_energy PUBLIC Threads::Threads)
# IEEE-compliant compute options for numerical solver targets (enables SIMD/FMA
# without fast-math; keeps NaN/Inf checks intact). Capture math stays strict below.
if(MSVC)
    set(TPMSHX_SOLVER_FP_OPTIONS /fp:precise)
    set(TPMSHX_ENERGY_ROW_FP_OPTION /fp:precise)
else()
    set(TPMSHX_SOLVER_FP_OPTIONS -fno-fast-math)
    set(TPMSHX_ENERGY_ROW_FP_OPTION -fno-fast-math)
endif()
target_compile_options(tpmshx_energy PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
set_property(SOURCE
    "${TPMSHX_ROOT}/native/solver/thermal/conservative_energy.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/enthalpy_sweeps.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/temperature_driver.cpp"
    "${TPMSHX_ROOT}/native/solver/flow/mac_face_projection.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/block_thermal_gmg.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/model_h_system.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/enthalpy_jacobian.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/model_h_2d.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/model_h_3d.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_flow.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/stage_capture_2d.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/stage_capture_3d.cpp"
    APPEND PROPERTY COMPILE_OPTIONS "${TPMSHX_ENERGY_ROW_FP_OPTION}")

add_library(tpmshx_temperature STATIC "${TPMSHX_ROOT}/native/solver/thermal/temperature_driver.cpp")
target_include_directories(tpmshx_temperature PUBLIC "${TPMSHX_ROOT}/native/include")
target_link_libraries(tpmshx_temperature PUBLIC tpmshx_energy)
target_include_directories(tpmshx_temperature SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_temperature PRIVATE EIGEN_MPL2_ONLY)
target_compile_options(tpmshx_temperature PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
add_library(tpmshx_quick_design STATIC "${TPMSHX_ROOT}/native/solver/quick_design/quick_design_driver.cpp")
target_include_directories(tpmshx_quick_design PUBLIC "${TPMSHX_ROOT}/native/include")
target_link_libraries(tpmshx_quick_design PUBLIC tpmshx_models tpmshx_temperature)
# Isolated pure-C-pointer SIMD kernels (no Eigen/CoolProp/nanobind ABI exposure).
add_library(tpmshx_simd_kernels STATIC "${TPMSHX_ROOT}/native/solver/linalg/simd_kernels.cpp")
target_include_directories(tpmshx_simd_kernels PUBLIC "${TPMSHX_ROOT}/native/solver")
if(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|X64)$")
    target_compile_options(tpmshx_simd_kernels PRIVATE /arch:AVX2 /fp:precise)
else()
    target_compile_options(tpmshx_simd_kernels PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
endif()

add_library(tpmshx_coupled_thermal STATIC
    "${TPMSHX_ROOT}/native/solver/thermal/coupled_gmres.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/block_thermal_gmg.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/coupled_thermal_linear.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/model_h_system.cpp")
target_include_directories(tpmshx_coupled_thermal PUBLIC "${TPMSHX_ROOT}/native/solver" "${TPMSHX_ROOT}/native/include")
target_include_directories(tpmshx_coupled_thermal SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_coupled_thermal PRIVATE EIGEN_MPL2_ONLY)
target_link_libraries(tpmshx_coupled_thermal PUBLIC tpmshx_models tpmshx_energy tpmshx_simd_kernels)
target_compile_options(tpmshx_coupled_thermal PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})

add_library(tpmshx_enthalpy STATIC "${TPMSHX_ROOT}/native/solver/thermal/enthalpy_driver.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/enthalpy_jacobian.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/enthalpy_eos.cpp")
target_include_directories(tpmshx_enthalpy PUBLIC "${TPMSHX_ROOT}/native/include")
target_include_directories(tpmshx_enthalpy SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_enthalpy PRIVATE EIGEN_MPL2_ONLY)
target_link_libraries(tpmshx_enthalpy PUBLIC tpmshx_coupled_thermal)
target_compile_options(tpmshx_enthalpy PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
add_library(tpmshx_model_h_2d STATIC "${TPMSHX_ROOT}/native/solver/thermal/model_h_2d.cpp")
target_link_libraries(tpmshx_model_h_2d PUBLIC tpmshx_coupled_thermal)
target_include_directories(tpmshx_model_h_2d SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_model_h_2d PRIVATE EIGEN_MPL2_ONLY)
target_compile_options(tpmshx_model_h_2d PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
add_library(tpmshx_model_h_3d STATIC "${TPMSHX_ROOT}/native/solver/thermal/model_h_3d.cpp")
target_link_libraries(tpmshx_model_h_3d PUBLIC tpmshx_coupled_thermal)
target_include_directories(tpmshx_model_h_3d SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_model_h_3d PRIVATE EIGEN_MPL2_ONLY)
target_compile_options(tpmshx_model_h_3d PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
add_library(tpmshx_mac_projection STATIC "${TPMSHX_ROOT}/native/solver/flow/mac_face_projection.cpp")
target_include_directories(tpmshx_mac_projection SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_mac_projection PRIVATE EIGEN_MPL2_ONLY)
target_link_libraries(tpmshx_mac_projection PUBLIC tpmshx_models tpmshx_energy tpmshx_simd_kernels SuperLU::LU Threads::Threads)
target_compile_options(tpmshx_mac_projection PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
include("${TPMSHX_ROOT}/engineering/native_build/cmake/pressure-reference.cmake")
add_custom_target(tpmshx_state_build_identity
    COMMAND "${CMAKE_COMMAND}"
        "-DTPMSHX_STATE_HEADER=${CMAKE_CURRENT_BINARY_DIR}/native_state_build.hpp"
        "-DTPMSHX_STATE_PLATFORM=${CMAKE_SYSTEM_NAME}:${CMAKE_SYSTEM_PROCESSOR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/write_state_build_id.cmake"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/native_state_build.hpp"
    VERBATIM)
add_library(tpmshx_run_state STATIC "${TPMSHX_ROOT}/native/solver/stage/full_run_state.cpp")
add_dependencies(tpmshx_run_state tpmshx_state_build_identity)
target_include_directories(tpmshx_run_state PUBLIC "${TPMSHX_ROOT}/native/include" "${TPMSHX_ROOT}/native/solver" "${TPMSHX_MODEL_INCLUDE_DIR}"
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
add_library(tpmshx_full_3d STATIC "${TPMSHX_ROOT}/native/solver/drivers/full_3d.cpp"
    "${TPMSHX_ROOT}/native/solver/drivers/full_3d_properties.cpp"
    "${TPMSHX_ROOT}/native/solver/drivers/full_3d_flow.cpp"
    "${TPMSHX_ROOT}/native/solver/drivers/full_3d_warm_start.cpp"
    "${TPMSHX_ROOT}/native/solver/drivers/full_3d_thermal.cpp"
    "${TPMSHX_ROOT}/native/solver/thermal/true_h_preparation.cpp")
target_link_libraries(tpmshx_full_3d PUBLIC tpmshx_run_state tpmshx_simple tpmshx_mac_projection
    tpmshx_model_h_2d tpmshx_model_h_3d tpmshx_enthalpy tpmshx_pressure_reference)
target_compile_options(tpmshx_full_3d PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})

add_library(tpmshx_refinement_2d STATIC "${TPMSHX_ROOT}/native/solver/flow/refinement_2d.cpp")
target_include_directories(tpmshx_refinement_2d PUBLIC "${TPMSHX_ROOT}/native/include" "${TPMSHX_ROOT}/native/solver")
add_library(tpmshx_full_2d STATIC "${TPMSHX_ROOT}/native/solver/drivers/full_2d.cpp")
target_link_libraries(tpmshx_full_2d PUBLIC tpmshx_run_state tpmshx_simple
    tpmshx_model_h_2d tpmshx_enthalpy tpmshx_pressure_reference tpmshx_models tpmshx_refinement_2d)
target_compile_options(tpmshx_refinement_2d PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
target_compile_options(tpmshx_full_2d PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
# Reuse the result arithmetic without a shared result-library dependency.
add_library(tpmshx_capture_math STATIC
    "${TPMSHX_ROOT}/native/numerics/recorded_report.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/execution_report.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_core.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_arithmetic.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_metrics.cpp"
    "${TPMSHX_ROOT}/native/postprocess/result_balance.cpp")
target_include_directories(tpmshx_capture_math PUBLIC "${TPMSHX_ROOT}/native/include" "${TPMSHX_ROOT}/native/solver" PRIVATE "${TPMSHX_MODEL_INCLUDE_DIR}")
set_target_properties(tpmshx_capture_math PROPERTIES CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
if(MSVC)
    target_compile_options(tpmshx_capture_math PRIVATE /W4 /WX /EHsc /fp:strict /utf-8)
else()
    target_compile_options(tpmshx_capture_math PRIVATE -Wall -Wextra -Wpedantic -Werror
        -fno-fast-math -ffp-contract=off -fno-builtin-pow)
endif()
add_library(tpmshx_solver_stage STATIC
    "${TPMSHX_ROOT}/native/solver/stage/stage_algorithms.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/prepared_mesh.cpp"
    "${TPMSHX_ROOT}/native/solver/drivers/full_2d_stage.cpp"
    "${TPMSHX_ROOT}/native/solver/drivers/full_3d_stage.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/stage_run.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/stage_run_3d.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/stage_capture_2d.cpp"
    "${TPMSHX_ROOT}/native/solver/stage/stage_capture_3d.cpp"
    "${TPMSHX_ROOT}/native/solver/quick_design/quick_design_solve.cpp"
    "${TPMSHX_ROOT}/native/solver/quick_design/quick_design_run.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_df_corrections.cpp"
    "${TPMSHX_ROOT}/native/preprocess/preparation_flow.cpp"
    "${TPMSHX_ROOT}/native/numerics/df_summary.cpp")
target_link_libraries(tpmshx_solver_stage PUBLIC tpmshx_quick_design tpmshx_full_2d tpmshx_full_3d PRIVATE tpmshx_capture_math)
target_compile_options(tpmshx_quick_design PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
target_compile_options(tpmshx_run_state PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
target_compile_options(tpmshx_solver_stage PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
include("${TPMSHX_ROOT}/native/bindings/nanobind.cmake")
tpmshx_bind_stage(solver)
target_compile_options(_tm1_solver PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
target_sources(_tm1_solver PRIVATE
    "${TPMSHX_ROOT}/native/bindings/solver_plane.cpp"
    "${TPMSHX_ROOT}/native/bindings/solver_plane_input.cpp"
    "${TPMSHX_ROOT}/native/bindings/solver_plane_capture.cpp"
    "${TPMSHX_ROOT}/native/bindings/solver_plane_evidence.cpp"
    "${TPMSHX_ROOT}/native/bindings/solver_plane_queries.cpp"
    "${TPMSHX_ROOT}/native/bindings/solver_volume.cpp"
    "${TPMSHX_ROOT}/native/bindings/solver_volume_input.cpp"
    "${TPMSHX_ROOT}/native/bindings/solver_volume_capture.cpp")
target_include_directories(_tm1_solver PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${TPMSHX_ROOT}/native/solver")
add_dependencies(_tm1_solver tpmshx_state_build_identity)
add_library(tpmshx_pressure STATIC "${TPMSHX_ROOT}/native/solver/flow/pressure_candidate.cpp"
    "${TPMSHX_ROOT}/native/solver/linalg/classical_amg.cpp")
if(APPLE)
    target_sources(tpmshx_pressure PRIVATE "${TPMSHX_ROOT}/native/solver/linalg/classical_amg_svd_lp64.cpp")
endif()
target_include_directories(tpmshx_pressure PUBLIC "${TPMSHX_ROOT}/native/include" "${TPMSHX_ROOT}/native/solver")
target_include_directories(tpmshx_pressure SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_pressure PRIVATE EIGEN_MPL2_ONLY)
target_link_libraries(tpmshx_pressure PUBLIC tpmshx_simd_kernels SuperLU::LU Threads::Threads)
target_compile_options(tpmshx_pressure PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})
add_library(tpmshx_simple STATIC "${TPMSHX_ROOT}/native/solver/flow/simple_pressure.cpp"
    "${TPMSHX_ROOT}/native/solver/flow/simple_convergence.cpp" "${TPMSHX_ROOT}/native/solver/flow/simple_2d.cpp"
    "${TPMSHX_ROOT}/native/solver/flow/simple_3d.cpp")
target_link_libraries(tpmshx_simple PUBLIC tpmshx_pressure)
target_include_directories(tpmshx_simple PRIVATE "${TPMSHX_MODEL_INCLUDE_DIR}")
target_include_directories(tpmshx_simple SYSTEM PRIVATE "${TPMSHX_NATIVE_DEPS_ROOT}/src/Eigen-5.0.1")
target_compile_definitions(tpmshx_simple PRIVATE EIGEN_MPL2_ONLY)
if(APPLE)
    target_link_libraries(tpmshx_simple PUBLIC "-framework Accelerate")
endif()
target_compile_options(tpmshx_simple PRIVATE ${TPMSHX_SOLVER_FP_OPTIONS})

set(warning_targets tpmshx_simd_kernels tpmshx_coupled_thermal tpmshx_run_state tpmshx_energy tpmshx_models tpmshx_temperature
    tpmshx_quick_design tpmshx_solver_stage tpmshx_enthalpy tpmshx_model_h_2d tpmshx_model_h_3d
    tpmshx_mac_projection tpmshx_pressure_reference tpmshx_full_3d tpmshx_refinement_2d
    tpmshx_full_2d tpmshx_pressure tpmshx_simple)
set_property(SOURCE
    "${TPMSHX_ROOT}/tests/cpp/conservative_energy_smoke.cpp"
    APPEND PROPERTY COMPILE_OPTIONS "${TPMSHX_ENERGY_ROW_FP_OPTION}")

add_executable(conservative_energy_smoke "${TPMSHX_ROOT}/tests/cpp/conservative_energy_smoke.cpp")
target_link_libraries(conservative_energy_smoke PRIVATE tpmshx_energy)

add_executable(simple_2d_smoke "${TPMSHX_ROOT}/tests/cpp/simple_2d_smoke.cpp")
target_link_libraries(simple_2d_smoke PRIVATE tpmshx_simple)

add_executable(simple_3d_unit "${TPMSHX_ROOT}/tests/cpp/simple_3d_unit.cpp")
target_link_libraries(simple_3d_unit PRIVATE tpmshx_simple)

add_executable(coupled_thermal_3d_unit "${TPMSHX_ROOT}/tests/cpp/coupled_thermal_3d_unit.cpp")
target_link_libraries(coupled_thermal_3d_unit PRIVATE tpmshx_model_h_3d)

list(APPEND warning_targets conservative_energy_smoke simple_2d_smoke simple_3d_unit coupled_thermal_3d_unit)
unset(TPMSHX_ENERGY_ROW_FP_OPTION)

foreach(target IN LISTS warning_targets)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endforeach()
