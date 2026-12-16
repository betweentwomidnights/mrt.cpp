#pragma once
#define PLUG_NAME "MRTIPlug2Embedded"
#define PLUG_MFR "the collabage patch"
#define PLUG_VERSION_HEX 0x00000700
#define PLUG_VERSION_STR "0.7.0"
#define PLUG_UNIQUE_ID 'MRem'
#define PLUG_MFR_ID 'Tcpa'
#define PLUG_URL_STR "https://github.com/betweentwomidnights/mrt.cpp"
#define PLUG_EMAIL_STR ""
#define PLUG_COPYRIGHT_STR "Copyright 2026 The Collabage Patch"
#define PLUG_CLASS_NAME MRTIPlug2Demo
#define BUNDLE_NAME "MRTIPlug2Embedded"
// The bundle ID, com.thecollabagepatch.<format>.MRTIPlug2Embedded, is used on macOS only.
#define BUNDLE_MFR "thecollabagepatch"
#define BUNDLE_DOMAIN "com"
#define SHARED_RESOURCES_SUBPATH "MRTIPlug2Embedded"
// The plug-in adds a stereo sidechain bus, so MRT3 can follow another track.
#if defined(VST3_API)
#define PLUG_CHANNEL_IO "2.2-2"
#else
#define PLUG_CHANNEL_IO "2-2"
#endif
#define PLUG_LATENCY 0
#define PLUG_TYPE 0
#define PLUG_DOES_MIDI_IN 0
#define PLUG_DOES_MIDI_OUT 0
#define PLUG_DOES_MPE 0
#define PLUG_DOES_STATE_CHUNKS 1
#define PLUG_HAS_UI 1
#define PLUG_WIDTH 570
// 62 points taller than MRTIPlug2Demo for the models strip.
#define PLUG_HEIGHT 582
#define PLUG_FPS 30
#define PLUG_SHARED_RESOURCES 0
#define PLUG_HOST_RESIZE 0
#define VST3_SUBCATEGORY "Fx"

#define APP_NUM_CHANNELS 2
#define APP_N_VECTOR_WAIT 0
#define APP_MULT 1
#define APP_COPY_AUV3 0
#define APP_SIGNAL_VECTOR_SIZE 64
#define ROBOTO_FN "Roboto-Regular.ttf"
