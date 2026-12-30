cmake_minimum_required(VERSION 3.16)
project(ccmpc_c LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
foreach(CFGCONFIG ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${CFGCONFIG} CFGUPPER)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFGUPPER} ${CMAKE_BINARY_DIR})
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CFGUPPER} ${CMAKE_BINARY_DIR})
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CFGUPPER} ${CMAKE_BINARY_DIR})
endforeach()

set(CORE_SRCS
    src/quad_dynamics.c
    src/env_corridor.c
    src/voxel_ocbe.c
    src/fov_depth_kf.c
    src/horizon_cov.c
    src/joint_nmpc.c
    src/smc_tracker.c
    src/ccmpc_api.c
)

function(ccmpc_apply_compile_options target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /O2 /W3)
    else()
        target_compile_options(${target_name} PRIVATE -O3 -Wall -Wextra)
    endif()
endfunction()

add_library(ccmpc_controller SHARED ${CORE_SRCS})
target_include_directories(ccmpc_controller PUBLIC include)
target_compile_definitions(ccmpc_controller PRIVATE CCMPC_BUILD_DLL)
ccmpc_apply_compile_options(ccmpc_controller)
if(UNIX)
    target_link_libraries(ccmpc_controller PRIVATE m)
endif()

add_executable(ccmpc_sim_optimized src/main.c ${CORE_SRCS})
target_include_directories(ccmpc_sim_optimized PRIVATE include)
target_compile_definitions(ccmpc_sim_optimized PRIVATE CCMPC_DEFAULT_RISK_MODE=0)
ccmpc_apply_compile_options(ccmpc_sim_optimized)
if(UNIX)
    target_link_libraries(ccmpc_sim_optimized PRIVATE m)
endif()

add_executable(ccmpc_sim_uniform src/main.c ${CORE_SRCS})
target_include_directories(ccmpc_sim_uniform PRIVATE include)
target_compile_definitions(ccmpc_sim_uniform PRIVATE CCMPC_DEFAULT_RISK_MODE=1)
ccmpc_apply_compile_options(ccmpc_sim_uniform)
if(UNIX)
    target_link_libraries(ccmpc_sim_uniform PRIVATE m)
endif()

add_executable(ccmpc_sim src/main.c ${CORE_SRCS})
target_include_directories(ccmpc_sim PRIVATE include)
target_compile_definitions(ccmpc_sim PRIVATE CCMPC_DEFAULT_RISK_MODE=0)
ccmpc_apply_compile_options(ccmpc_sim)
if(UNIX)
    target_link_libraries(ccmpc_sim PRIVATE m)
endif()
