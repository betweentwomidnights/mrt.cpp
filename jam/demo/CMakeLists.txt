iplug_add_plugin(MRTIPlug2Demo
  SOURCES ../MRTIPlug2Demo.cpp ../MRTIPlug2Demo.h ../GaryControls.h resources/resource.h
  RESOURCES "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts/Roboto-Regular.ttf"
  LINK mrt-jam-stream
  RC_INCLUDE_DIRS "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts"
  FORMATS APP VST3)
