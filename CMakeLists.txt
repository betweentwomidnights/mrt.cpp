cmake_minimum_required(VERSION 3.20)
project(mrt_cpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
option(MRT_CUDA "Build the GGML CUDA backend" OFF)
if(MRT_CUDA)
    set(GGML_CUDA ON CACHE BOOL "Build the GGML CUDA backend" FORCE)
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init --recursive ggml")
endif()
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(ggml)

add_library(mrt STATIC src/model.cpp src/runtime.cpp src/spectrostream.cpp src/wav.cpp)
target_compile_features(mrt PUBLIC cxx_std_17)
target_include_directories(mrt SYSTEM PRIVATE vendor)
target_link_libraries(mrt PRIVATE ggml)

add_executable(mrt-generate src/main.cpp)
target_link_libraries(mrt-generate PRIVATE mrt)

add_executable(mrt-codec src/codec-main.cpp)
target_link_libraries(mrt-codec PRIVATE mrt)
