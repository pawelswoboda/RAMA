cmake_minimum_required(VERSION 3.22.1)

option(WITH_CUDA "Compile GPU components" ON)

if(WITH_CUDA)
    project(RAMA LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math --extended-lambda")
    set(CMAKE_CUDA_ARCHITECTURES native)
    # One device-linked GPU module per binary instead of one per source file: CUDA loads modules lazily, and loading
    # many of them fell inside the timed solve (30-40 ms per run).
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
else()
    project(RAMA LANGUAGES CXX)
endif()

include_directories(include)

add_library(RAMA INTERFACE)
target_include_directories(RAMA INTERFACE include/)
target_compile_features(RAMA INTERFACE cxx_std_17)

# Apple clang on arm64 may reject -march=native.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native RAMA_HAS_MARCH_NATIVE)
if(RAMA_HAS_MARCH_NATIVE)
    target_compile_options(RAMA INTERFACE -march=native)
endif()
target_compile_options(RAMA INTERFACE -fPIC)

if(WITH_CUDA)
    # Define global Thrust execution backend flags
    # GPU targets use CUDA device system
    set(GPU_COMPILE_DEFINITIONS
        THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA
        THRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP)
endif()

# CPU targets use CPP device system (sequential, no OpenMP)
set(CPU_COMPILE_DEFINITIONS
    THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CPP
    THRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP)

# Compiler options to undefine and redefine Thrust backend for CPU targets
set(CPU_COMPILE_OPTIONS
    -UTHRUST_DEVICE_SYSTEM
    -UTHRUST_HOST_SYSTEM
    -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CPP
    -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP)

# external dependencies
set(CPM_DOWNLOAD_VERSION 0.34.0)

if(CPM_SOURCE_CACHE)
  set(CPM_DOWNLOAD_LOCATION "${CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
elseif(DEFINED ENV{CPM_SOURCE_CACHE})
  set(CPM_DOWNLOAD_LOCATION "$ENV{CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
else()
  set(CPM_DOWNLOAD_LOCATION "${CMAKE_BINARY_DIR}/cmake/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
endif()

if(NOT (EXISTS ${CPM_DOWNLOAD_LOCATION}))
  message(STATUS "Downloading CPM.cmake to ${CPM_DOWNLOAD_LOCATION}")
  file(DOWNLOAD
       https://github.com/TheLartians/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake
       ${CPM_DOWNLOAD_LOCATION}
  )
endif()

include(${CPM_DOWNLOAD_LOCATION})

CPMAddPackage(
    NAME pybind11
    GIT_TAG master
    GITHUB_REPOSITORY pybind/pybind11
    OPTIONS
    "PYBIND11_CPP_STANDARD -std=c++17"
    "PYBIND11_INSTALL ON CACHE BOOL"
)
find_package(pybind11 REQUIRED)

CPMAddPackage(
    NAME CCCL
    GITHUB_REPOSITORY nvidia/cccl
    GIT_TAG v3.2.1
)

# Expose only CCCL headers on the base RAMA interface target. CCCL::CCCL
# transitively requires CUDA::cudart_static (via CUB), which breaks CPU-only
# targets on systems without libcudart_static.a. GPU targets (rama_gpu) link
# CCCL::CCCL explicitly so they get the full runtime dependency.
target_include_directories(RAMA INTERFACE
    "${CCCL_SOURCE_DIR}/thrust"
    "${CCCL_SOURCE_DIR}/cub"
    "${CCCL_SOURCE_DIR}/libcudacxx/include"
)

CPMAddPackage("gh:CLIUtils/CLI11#main")
target_include_directories(RAMA INTERFACE "${CLI11_SOURCE_DIR}/include")

option(WITH_TORCH "Compile with PyTorch support" OFF)

if(WITH_TORCH)
    if(NOT WITH_CUDA)
        message(FATAL_ERROR "WITH_TORCH requires WITH_CUDA=ON")
    endif()
    message(STATUS "Compiling with PyTorch support")
    find_package(Torch REQUIRED)
    add_definitions(-DWITH_TORCH)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
else()
    message("Compiling without PyTorch support")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_subdirectory(src)
enable_testing()
add_subdirectory(test)
