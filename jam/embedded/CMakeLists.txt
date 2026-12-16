# MRT3 and GGML load inside the host, so the plug-in ships a runtime whose
# GGML libraries have private names (MRT_PRIVATE_GGML); see ci/package-jam.py.
iplug_add_plugin(MRTIPlug2Embedded
  SOURCES ../MRTIPlug2Demo.cpp ../MRTIPlug2Demo.h ../GaryControls.h resources/resource.h
  RESOURCES "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts/Roboto-Regular.ttf"
  LINK mrt-jam-stream
  DEFINES MRT_JAM_EMBEDDED=1
  RC_INCLUDE_DIRS "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts"
  FORMATS APP VST3)
