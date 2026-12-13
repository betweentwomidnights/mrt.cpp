cmake_minimum_required(VERSION 3.20)
project(DariusInThePlug VERSION 0.5.0 LANGUAGES C CXX)
if(NOT WIN32)
  message(FATAL_ERROR "This darius-in-the-plug build targets Windows")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(IPLUG2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/iPlug2" CACHE PATH "iPlug2 source directory")
set(IPLUG_DEPLOY_PLUGINS OFF CACHE BOOL "" FORCE)
include("${IPLUG2_DIR}/iPlug2.cmake")
find_package(iPlug2 REQUIRED)
add_library(mrt-jam-stream STATIC SparkStream.cpp LocalStream.cpp TakeRecorder.cpp)
target_compile_definitions(mrt-jam-stream PRIVATE NOMINMAX)
target_include_directories(mrt-jam-stream PRIVATE ../include)
target_link_libraries(mrt-jam-stream PUBLIC winhttp shell32 ole32)
# The VST3 shares the app's source. It reaches MRT3 through a Darius server,
# such as gary4local's, so the model never loads inside the host.
iplug_add_plugin(darius-in-the-plug
  SOURCES DariusInThePlug.cpp DariusInThePlug.h GaryControls.h resources/resource.h
  LINK mrt-jam-stream
  RC_INCLUDE_DIRS "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts"
  FORMATS APP VST3)
add_executable(mrt-jam-probe Probe.cpp)
target_link_libraries(mrt-jam-probe PRIVATE mrt-jam-stream)
