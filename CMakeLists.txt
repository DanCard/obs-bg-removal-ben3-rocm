cmake_minimum_required(VERSION 3.20)
project(neon-obs-ben3 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(ggml REQUIRED)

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
