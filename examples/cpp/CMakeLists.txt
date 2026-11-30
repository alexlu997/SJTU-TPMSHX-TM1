cmake_minimum_required(VERSION 3.31.8)
project(tpmshx_external_consumer LANGUAGES CXX)
enable_testing()

find_package(tpmshx CONFIG REQUIRED)
if("preparation" IN_LIST tpmshx_AVAILABLE_COMPONENTS AND "solver" IN_LIST tpmshx_AVAILABLE_COMPONENTS)
    find_package(tpmshx CONFIG REQUIRED COMPONENTS preparation solver)
    foreach(example IN ITEMS air_2d uniform_2d continuous_2d offset_2d resume_2d run_3d quick_design)
        add_executable(${example} ${example}.cpp)
        target_compile_features(${example} PRIVATE cxx_std_17)
        target_link_libraries(${example} PRIVATE tpmshx::preparation tpmshx::solver)
        if(WIN32)
            foreach(component IN ITEMS preparation solver)
                add_custom_command(TARGET ${example} POST_BUILD
                    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                        "$<TARGET_FILE:tpmshx::${component}>" "$<TARGET_FILE_DIR:${example}>")
            endforeach()
        endif()
    endforeach()
    # Exercise the installed SDK through the main workflows.
    foreach(example IN ITEMS air_2d continuous_2d resume_2d run_3d quick_design)
        add_test(NAME ${example} COMMAND ${example})
    endforeach()
endif()

if("preparation" IN_LIST tpmshx_AVAILABLE_COMPONENTS)
    find_package(tpmshx CONFIG REQUIRED COMPONENTS preparation)
    foreach(example prepare_spatial_cache_2d prepare_continuous_3d prepare_spatial_3d prepare_quick_design)
        add_executable(${example} ${example}.cpp)
        target_compile_features(${example} PRIVATE cxx_std_17)
        target_link_libraries(${example} PRIVATE tpmshx::preparation)
        if(WIN32)
            add_custom_command(TARGET ${example} POST_BUILD
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "$<TARGET_FILE:tpmshx::preparation>" "$<TARGET_FILE_DIR:${example}>")
        endif()
    endforeach()
    add_test(NAME prepare_spatial_cache_2d COMMAND prepare_spatial_cache_2d)
endif()
