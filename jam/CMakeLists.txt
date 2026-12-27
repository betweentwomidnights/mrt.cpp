cmake_minimum_required(VERSION 3.20)
project(MRTIPlug2Demo VERSION 0.8.0 LANGUAGES C CXX)
if(NOT WIN32 AND NOT APPLE)
  message(FATAL_ERROR "MRTIPlug2Demo builds for Windows and macOS")
endif()
if(APPLE)
  # The embedded app ships darius's macOS runtime, which needs macOS 14 and
  # Apple Silicon. Both products target the same.
  set(CMAKE_OSX_DEPLOYMENT_TARGET 14.0 CACHE STRING "" FORCE)
  set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "" FORCE)
  enable_language(OBJC OBJCXX)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(IPLUG2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/iPlug2" CACHE PATH "iPlug2 source directory")
set(IPLUG_DEPLOY_PLUGINS OFF CACHE BOOL "" FORCE)
include("${IPLUG2_DIR}/iPlug2.cmake")
find_package(iPlug2 REQUIRED)

# The stream, take recorder and model store the products share.
add_library(mrt-jam-stream STATIC SparkStream.cpp LocalStream.cpp LocalRuntime.cpp KeysEngine.cpp TakeRecorder.cpp ModelStore.cpp Platform.cpp Presets.cpp)
target_include_directories(mrt-jam-stream PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ../include)
if(WIN32)
  target_compile_definitions(mrt-jam-stream PRIVATE NOMINMAX)
  target_link_libraries(mrt-jam-stream PUBLIC winhttp shell32 ole32 bcrypt)
else()
  target_link_libraries(mrt-jam-stream PUBLIC ${CMAKE_DL_LIBS})
endif()

# MRTIPlug2Demo: the app and VST3 that connect to a darius server, such as
# gary4local's, so the model never loads inside the host.
add_subdirectory(demo)
# MRTIPlug2Embedded: the app and VST3 that run MRT3 in their own process
# through the bundled mrt-runtime and download their models from inside the UI.
add_subdirectory(embedded)
# MRT2Keys: the instrument that plays MRT2 from MIDI notes, in its own process
# through the same runtime. It downloads its models too.
add_subdirectory(keys)

add_executable(mrt-jam-probe Probe.cpp)
target_link_libraries(mrt-jam-probe PRIVATE mrt-jam-stream)
add_executable(mrt-jam-models ModelsTool.cpp)
target_link_libraries(mrt-jam-models PRIVATE mrt-jam-stream)
add_executable(mrt-keys-probe KeysProbe.cpp)
target_link_libraries(mrt-keys-probe PRIVATE mrt-jam-stream)
