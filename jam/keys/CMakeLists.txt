# MRT2 and GGML load inside the host, so the plug-in needs the same privately
# named runtime as MRTIPlug2Embedded.
iplug_add_plugin(MRT2Keys
  SOURCES ../MRT2Keys.cpp ../MRT2Keys.h ../JamControls.h resources/resource.h
  RESOURCES "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts/Roboto-Regular.ttf"
  LINK mrt-jam-stream
  RC_INCLUDE_DIRS "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts"
  FORMATS APP VST3)
