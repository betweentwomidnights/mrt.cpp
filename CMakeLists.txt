cmake_minimum_required(VERSION 3.20)
project(mrt_cpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
option(MRT_CUDA "Build the GGML CUDA backend" OFF)
option(MRT_VULKAN "Build the GGML Vulkan backend" OFF)
option(MRT_MUSICCOCA "Build native MusicCoCa prompts with LiteRT and SentencePiece" OFF)
if(MRT_CUDA)
    set(GGML_CUDA ON CACHE BOOL "Build the GGML CUDA backend" FORCE)
endif()
if(MRT_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "Build the GGML Vulkan backend" FORCE)
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init --recursive ggml")
endif()
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(ggml)
if(MRT_VULKAN)
    # This GGML revision uses SPIR-V opcodes without including their header.
    find_package(SPIRV-Headers CONFIG REQUIRED)
    target_link_libraries(ggml-vulkan PRIVATE SPIRV-Headers::SPIRV-Headers)
    target_precompile_headers(ggml-vulkan PRIVATE <spirv/unified1/spirv.hpp>)
endif()

add_library(mrt STATIC src/model.cpp src/runtime.cpp src/spectrostream.cpp src/wav.cpp)
target_compile_features(mrt PUBLIC cxx_std_17)
target_include_directories(mrt SYSTEM PRIVATE vendor)
target_link_libraries(mrt PRIVATE ggml)
if(MRT_CUDA)
    find_package(CUDAToolkit QUIET)
    if(TARGET CUDA::nvtx3)
        target_link_libraries(mrt PUBLIC CUDA::nvtx3)
        target_compile_definitions(mrt PUBLIC MRT_HAS_NVTX)
    endif()
endif()

add_executable(mrt-generate src/main.cpp)
target_link_libraries(mrt-generate PRIVATE mrt)

add_executable(mrt-codec src/codec-main.cpp)
target_link_libraries(mrt-codec PRIVATE mrt)

if(MRT_MUSICCOCA)
    find_path(MRT_LITERT_INCLUDE_DIR NAMES litert/c/litert_compiled_model.h REQUIRED)
    find_library(MRT_LITERT_LIBRARY NAMES LiteRt REQUIRED)
    find_path(MRT_SENTENCEPIECE_INCLUDE_DIR NAMES sentencepiece_processor.h REQUIRED)
    find_library(MRT_SENTENCEPIECE_LIBRARY NAMES sentencepiece REQUIRED)
    find_package(ICU REQUIRED COMPONENTS uc)

    # Source checkouts carry a template where the SDK installs a configured header.
    set(litert_generated "${CMAKE_CURRENT_BINARY_DIR}/litert-headers")
    if(NOT EXISTS "${MRT_LITERT_INCLUDE_DIR}/litert/build_common/build_config.h")
        configure_file("${MRT_LITERT_INCLUDE_DIR}/litert/build_common/build_config.h.in"
            "${litert_generated}/litert/build_common/build_config.h")
    endif()

    add_library(mrt-musiccoca-lib STATIC src/musiccoca.cpp)
    target_compile_features(mrt-musiccoca-lib PUBLIC cxx_std_17)
    target_include_directories(mrt-musiccoca-lib SYSTEM PRIVATE
        "${MRT_LITERT_INCLUDE_DIR}" "${litert_generated}" "${MRT_SENTENCEPIECE_INCLUDE_DIR}")
    target_link_libraries(mrt-musiccoca-lib PRIVATE mrt
        "${MRT_LITERT_LIBRARY}" "${MRT_SENTENCEPIECE_LIBRARY}" ICU::uc)

    add_executable(mrt-musiccoca src/musiccoca-main.cpp)
    target_link_libraries(mrt-musiccoca PRIVATE mrt-musiccoca-lib)
    target_link_libraries(mrt-generate PRIVATE mrt-musiccoca-lib)
    target_compile_definitions(mrt-generate PRIVATE MRT_HAS_MUSICCOCA)
endif()
