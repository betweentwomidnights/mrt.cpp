cmake_minimum_required(VERSION 3.20)
project(mrt_cpp VERSION 0.6.0 LANGUAGES C CXX)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
option(MRT_CUDA "Build the GGML CUDA backend" OFF)
option(MRT_VULKAN "Build the GGML Vulkan backend" OFF)
option(MRT_METAL "Build the GGML Metal backend" OFF)
option(MRT_MUSICCOCA "Build native MusicCoCa prompts with LiteRT and SentencePiece" OFF)
option(MRT_BUILD_TESTS "Build MRT runtime contract tests" OFF)
if(MRT_CUDA)
    set(GGML_CUDA ON CACHE BOOL "Build the GGML CUDA backend" FORCE)
endif()
if(MRT_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "Build the GGML Vulkan backend" FORCE)
endif()
if(MRT_METAL)
    set(GGML_METAL ON CACHE BOOL "Build the GGML Metal backend" FORCE)
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init --recursive ggml")
endif()
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

# A plug-in shares its process with the host and every other plug-in. Windows
# hands a DLL already loaded under a name to the next module that imports that
# name, and macOS does the same by install name, so a plug-in shipping plain
# ggml* libraries can end up running another plug-in's ggml. MRT_PRIVATE_GGML
# names them after the ggml commit instead (mrt-3957decb-ggml-base.dll), as
# sa3.cpp's SA3_PRIVATE_GGML does. Off by default: darius releases keep the
# plain names gary4local expects. ci/build-ggml-cuda.ps1 -PrivateGgml builds
# a matching ggml-cuda.
option(MRT_PRIVATE_GGML "Name ggml's shared libraries mrt-<ggml commit>-ggml* (for plug-ins)" OFF)
if(MRT_PRIVATE_GGML)
    if(DEFINED BUILD_SHARED_LIBS AND NOT BUILD_SHARED_LIBS)
        message(FATAL_ERROR "MRT_PRIVATE_GGML names shared libraries; it cannot be used with a static ggml")
    endif()
    find_package(Git REQUIRED)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C ggml rev-parse --short=8 HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE _mrt_ggml_short
        OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _mrt_git_result)
    if(NOT _mrt_git_result EQUAL 0 OR NOT _mrt_ggml_short)
        message(FATAL_ERROR "MRT_PRIVATE_GGML needs git to read the ggml commit")
    endif()
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C ggml status --porcelain --untracked-files=no
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE _mrt_ggml_dirty
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(_mrt_ggml_prefix "mrt-${_mrt_ggml_short}-")
    if(_mrt_ggml_dirty)
        # Local ggml edits are not the commit the name claims; keep them from matching a clean build.
        set(_mrt_ggml_prefix "mrt-${_mrt_ggml_short}-dirty-")
        message(WARNING "ggml has local changes; its libraries are named ${_mrt_ggml_prefix}ggml*")
    endif()
    set(GGML_LIBRARY_PREFIX "${_mrt_ggml_prefix}" CACHE STRING "prefix for ggml's shared library file names" FORCE)
    set(MRT_COMPUTED_GGML_PREFIX "${_mrt_ggml_prefix}" CACHE INTERNAL "")
    message(STATUS "MRT_PRIVATE_GGML: ggml libraries are named ${_mrt_ggml_prefix}ggml*")
elseif(DEFINED MRT_COMPUTED_GGML_PREFIX AND GGML_LIBRARY_PREFIX STREQUAL MRT_COMPUTED_GGML_PREFIX)
    # Switched back off: drop the name this option chose.
    set(GGML_LIBRARY_PREFIX "" CACHE STRING "prefix for ggml's shared library file names" FORCE)
    unset(MRT_COMPUTED_GGML_PREFIX CACHE)
endif()
# ggml's asserts put __FILE__ in the binary: a path from the repository's root, not from the build machine's home folder.
# MSVC has no documented option for this.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT MSVC)
    foreach(_language C CXX OBJC OBJCXX)
        add_compile_options("$<$<COMPILE_LANGUAGE:${_language}>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>")
    endforeach()
endif()
add_subdirectory(ggml)
if(MRT_VULKAN)
    # This GGML revision uses SPIR-V opcodes without including their header.
    find_package(SPIRV-Headers CONFIG REQUIRED)
    target_link_libraries(ggml-vulkan PRIVATE SPIRV-Headers::SPIRV-Headers)
    target_precompile_headers(ggml-vulkan PRIVATE <spirv/unified1/spirv.hpp>)
endif()

add_library(mrt STATIC src/generation.cpp src/model.cpp src/offline.cpp src/runtime.cpp src/score.cpp src/spectrostream.cpp src/stream.cpp src/wav.cpp)
set_target_properties(mrt PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
target_compile_features(mrt PUBLIC cxx_std_17)
target_include_directories(mrt SYSTEM PRIVATE vendor)
target_link_libraries(mrt PRIVATE ggml)
if(WIN32)
    target_compile_definitions(mrt PUBLIC NOMINMAX)
    if(GGML_BACKEND_DL AND NOT GGML_BACKEND_DIR)
        target_compile_definitions(mrt PRIVATE MRT_COLOCATED_BACKENDS)
    endif()
endif()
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

add_library(mrt-runtime SHARED src/c_api.cpp)
set_target_properties(mrt-runtime PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_include_directories(mrt-runtime PUBLIC include)
target_link_libraries(mrt-runtime PRIVATE mrt)
target_compile_definitions(mrt-runtime PRIVATE MRT_RUNTIME_EXPORTS MRT_RUNTIME_VERSION="${PROJECT_VERSION}")

if(MRT_BUILD_TESTS)
    enable_testing()
    add_executable(mrt-abi-test tests/c_api_test.c)
    set_target_properties(mrt-abi-test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_link_libraries(mrt-abi-test PRIVATE mrt-runtime)
    add_test(NAME mrt-abi-contract COMMAND mrt-abi-test)
    add_executable(mrt-priming-test tests/priming_test.cpp)
    target_compile_features(mrt-priming-test PRIVATE cxx_std_17)
    target_include_directories(mrt-priming-test PRIVATE src)
    add_test(NAME mrt-priming-contract COMMAND mrt-priming-test)
    add_executable(mrt-generation-test tests/generation_test.cpp)
    target_include_directories(mrt-generation-test PRIVATE src)
    target_link_libraries(mrt-generation-test PRIVATE mrt)
    add_test(NAME mrt-generation-contract COMMAND mrt-generation-test)
    add_executable(mrt-score-test tests/score_test.cpp)
    target_include_directories(mrt-score-test PRIVATE src)
    target_link_libraries(mrt-score-test PRIVATE mrt)
    add_test(NAME mrt-score-contract COMMAND mrt-score-test)
    add_executable(mrt-transcribe-test tests/transcribe_test.cpp src/transcribe.cpp vendor/yyjson/yyjson.c)
    target_include_directories(mrt-transcribe-test PRIVATE src)
    target_include_directories(mrt-transcribe-test SYSTEM PRIVATE vendor/yyjson)
    target_link_libraries(mrt-transcribe-test PRIVATE mrt)
    add_test(NAME mrt-transcribe-contract COMMAND mrt-transcribe-test)
endif()

if(MRT_MUSICCOCA)
    find_path(MRT_LITERT_INCLUDE_DIR NAMES litert/c/litert_compiled_model.h REQUIRED)
    find_library(MRT_LITERT_LIBRARY NAMES LiteRt REQUIRED)
    find_path(MRT_SENTENCEPIECE_INCLUDE_DIR NAMES sentencepiece_processor.h REQUIRED)
    find_library(MRT_SENTENCEPIECE_LIBRARY NAMES sentencepiece REQUIRED)
    # Prompts are lowercased with the platform's Unicode library: ICU on
    # Windows and Linux, CoreFoundation on macOS.
    if(WIN32)
        set(mrt_icu icu)
    elseif(APPLE)
        set(mrt_icu "-framework CoreFoundation")
    else()
        find_package(ICU REQUIRED COMPONENTS uc)
        set(mrt_icu ICU::uc)
    endif()

    # Source checkouts carry a template where the SDK installs a configured header.
    set(litert_generated "${CMAKE_CURRENT_BINARY_DIR}/litert-headers")
    if(NOT EXISTS "${MRT_LITERT_INCLUDE_DIR}/litert/build_common/build_config.h")
        configure_file("${MRT_LITERT_INCLUDE_DIR}/litert/build_common/build_config.h.in"
            "${litert_generated}/litert/build_common/build_config.h")
    endif()

    add_library(mrt-musiccoca-lib STATIC src/musiccoca.cpp)
    set_target_properties(mrt-musiccoca-lib PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
    target_compile_features(mrt-musiccoca-lib PUBLIC cxx_std_17)
    target_include_directories(mrt-musiccoca-lib SYSTEM PRIVATE
        "${MRT_LITERT_INCLUDE_DIR}" "${litert_generated}" "${MRT_SENTENCEPIECE_INCLUDE_DIR}")
    target_link_libraries(mrt-musiccoca-lib PRIVATE mrt
        "${MRT_LITERT_LIBRARY}" "${MRT_SENTENCEPIECE_LIBRARY}" ${mrt_icu})

    add_executable(mrt-musiccoca src/musiccoca-main.cpp)
    target_link_libraries(mrt-musiccoca PRIVATE mrt-musiccoca-lib)
    target_link_libraries(mrt-generate PRIVATE mrt-musiccoca-lib)
    target_compile_definitions(mrt-generate PRIVATE MRT_HAS_MUSICCOCA)
    target_link_libraries(mrt-runtime PRIVATE mrt-musiccoca-lib)
    target_compile_definitions(mrt-runtime PRIVATE MRT_HAS_MUSICCOCA)

    add_executable(darius-server src/darius-server.cpp src/transcribe.cpp vendor/cpp-httplib/httplib.cpp vendor/yyjson/yyjson.c)
    target_include_directories(darius-server SYSTEM PRIVATE vendor/cpp-httplib vendor/yyjson)
    target_compile_definitions(darius-server PRIVATE MRT_RUNTIME_VERSION="${PROJECT_VERSION}"
        CPPHTTPLIB_WEBSOCKET_MAX_PAYLOAD_LENGTH=16384)
    target_link_libraries(darius-server PRIVATE mrt-runtime mrt-musiccoca-lib ggml)
    if(WIN32)
        target_link_libraries(darius-server PRIVATE ws2_32)
    endif()
endif()
