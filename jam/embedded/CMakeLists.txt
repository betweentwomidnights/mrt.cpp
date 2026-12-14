# The app only: a plug-in would load MRT3 and GGML inside the DAW.
iplug_add_plugin(MRTIPlug2Embedded
  SOURCES ../MRTIPlug2Demo.cpp ../MRTIPlug2Demo.h ../GaryControls.h resources/resource.h
  RESOURCES "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts/Roboto-Regular.ttf"
  LINK mrt-jam-stream
  DEFINES MRT_JAM_EMBEDDED=1
  RC_INCLUDE_DIRS "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts"
  FORMATS APP)
