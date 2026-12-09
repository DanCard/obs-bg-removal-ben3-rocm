cmake_minimum_required(VERSION 3.20)
project(neon-obs-ben3 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(ggml REQUIRED)
find_package(libobs REQUIRED)

# Optional native ROCm 10.2 HIP + hipBLAS + MIOpen backend (gfx1151)
set(ROCM_ROOT "/opt/rocm/core-10.2" CACHE PATH "ROCm core SDK root")
set(ROCM_GPU_ARCH "gfx1151" CACHE STRING "Target AMD GPU architecture")
option(BEN3_WITH_ROCM "Build native ROCm HIP+MIOpen backend if available" ON)

set(BEN3_ENGINE_EXTRA_OBJS "")
set(BEN3_ENGINE_EXTRA_LIBS "")
set(BEN3_ENGINE_EXTRA_DEFS "")
set(BEN3_ENGINE_RPATHS "")

if(BEN3_WITH_ROCM AND EXISTS "${ROCM_ROOT}/bin/hipcc" AND EXISTS "${ROCM_ROOT}/lib/libMIOpen.so")
    message(STATUS "Enabling native ROCm backend: ${ROCM_ROOT} (arch=${ROCM_GPU_ARCH})")
    set(BEN3_ROCM_OBJ "${CMAKE_CURRENT_BINARY_DIR}/ben3_rocm.hip.o")
    add_custom_command(
        OUTPUT "${BEN3_ROCM_OBJ}"
        COMMAND "${ROCM_ROOT}/bin/hipcc"
            -O3 -std=c++17 -fPIC
            --offload-arch=${ROCM_GPU_ARCH}
            -I"${CMAKE_CURRENT_SOURCE_DIR}/src/engine"
            -I"${ROCM_ROOT}/include"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ben3_rocm.hip"
            -o "${BEN3_ROCM_OBJ}"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ben3_rocm.hip"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ben3_rocm.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ben3_engine.hpp"
        COMMENT "Compiling ben3_rocm.hip for ${ROCM_GPU_ARCH}"
    )
    list(APPEND BEN3_ENGINE_EXTRA_OBJS "${BEN3_ROCM_OBJ}")
    list(APPEND BEN3_ENGINE_EXTRA_LIBS
        "${ROCM_ROOT}/lib/libamdhip64.so"
        "${ROCM_ROOT}/lib/libhipblas.so"
        "${ROCM_ROOT}/lib/libMIOpen.so"
    )
    list(APPEND BEN3_ENGINE_EXTRA_DEFS BEN3_ENABLE_ROCM=1)
    list(APPEND BEN3_ENGINE_RPATHS "${ROCM_ROOT}/lib")
endif()

# Core inference engine
add_library(ben3_engine STATIC
    src/engine/ben3_engine.cpp
    ${BEN3_ENGINE_EXTRA_OBJS}
)
target_include_directories(ben3_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine
)
target_compile_definitions(ben3_engine PUBLIC
    ${BEN3_ENGINE_EXTRA_DEFS}
)
target_link_libraries(ben3_engine PUBLIC
    ggml::ggml
    ${BEN3_ENGINE_EXTRA_LIBS}
)

# Standalone CLI tool
add_executable(ben3_cli
    src/cli/ben3_cli.cpp
)
target_link_libraries(ben3_cli PRIVATE
    ben3_engine
)
if(BEN3_ENGINE_RPATHS)
    set_target_properties(ben3_cli PROPERTIES
        BUILD_RPATH "${BEN3_ENGINE_RPATHS}"
        INSTALL_RPATH "${BEN3_ENGINE_RPATHS}"
    )
endif()

# OBS Studio video filter plugin module
add_library(neon-obs-ben3 MODULE
    src/obs/obs_ben3_plugin.cpp
)
set_target_properties(neon-obs-ben3 PROPERTIES
    PREFIX ""
)
target_include_directories(neon-obs-ben3 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/obs
)
target_link_libraries(neon-obs-ben3 PRIVATE
    ben3_engine
    OBS::libobs
)
if(BEN3_ENGINE_RPATHS)
    set_target_properties(neon-obs-ben3 PROPERTIES
        BUILD_RPATH "${BEN3_ENGINE_RPATHS}"
        INSTALL_RPATH "${BEN3_ENGINE_RPATHS}"
    )
endif()

# User OBS plugin install target
set(OBS_USER_PLUGIN_DIR "$ENV{HOME}/.config/obs-studio/plugins/neon-obs-ben3")
add_custom_target(install-obs
    DEPENDS neon-obs-ben3
    COMMAND ${CMAKE_COMMAND} -E make_directory "${OBS_USER_PLUGIN_DIR}/bin/64bit"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${OBS_USER_PLUGIN_DIR}/data"
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:neon-obs-ben3> "${OBS_USER_PLUGIN_DIR}/bin/64bit/neon-obs-ben3.so"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/src/obs/ben3_mask.effect" "${OBS_USER_PLUGIN_DIR}/data/ben3_mask.effect"
    COMMAND ${CMAKE_COMMAND} -E create_symlink "${CMAKE_CURRENT_SOURCE_DIR}/models/ben3-fp16.gguf" "${OBS_USER_PLUGIN_DIR}/data/ben3-fp16.gguf"
    COMMENT "Installing neon-obs-ben3 plugin to ${OBS_USER_PLUGIN_DIR}"
)

# Unit tests
enable_testing()

add_executable(test_engine_math
    tests/test_engine_math.cpp
)
target_link_libraries(test_engine_math PRIVATE
    ben3_engine
)
if(BEN3_ENGINE_RPATHS)
    set_target_properties(test_engine_math PROPERTIES
        BUILD_RPATH "${BEN3_ENGINE_RPATHS}"
    )
endif()
add_test(NAME test_engine_math COMMAND test_engine_math)

add_executable(test_crop_math
    tests/test_crop_math.cpp
)
target_include_directories(test_crop_math PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/obs
)
add_test(NAME test_crop_math COMMAND test_crop_math)

add_executable(test_obs_load
    tests/test_obs_load.cpp
)
target_link_libraries(test_obs_load PRIVATE
    OBS::libobs
)
add_test(NAME test_obs_load
    COMMAND test_obs_load $<TARGET_FILE:neon-obs-ben3> "${CMAKE_CURRENT_SOURCE_DIR}/src/obs"
)
