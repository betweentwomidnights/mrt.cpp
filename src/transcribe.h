#pragma once

#include "score.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

// Turns a recording into notes MRT2 can play, with yue2.cpp's transcriber and
// the SheetSage2 model. Both are optional and belong to yuey, so this only runs them.
namespace mrt {

struct Transcriber {
    std::filesystem::path program;  // yue2-transcribe
    std::filesystem::path model;    // SheetSage2 GGUF
    bool cpu = false;               // Otherwise the program picks its device.
    bool available() const;
};

struct Transcription {
    std::vector<BeatNote> melody;
    std::vector<BeatNote> chords;
};

// Chords are named as SheetSage2 names them, such as "F#:min7/b3". Empty for none.
std::vector<int> chord_pitches(std::string_view name);

// Reads the transcriber's events. SheetSage2 estimates its own tempo, and can hear
// half or double, so notes go where they were heard and are counted at this BPM.
// They snap to a quarter of a beat, and end with the recording.
Transcription place_events(std::string_view json, double bpm, double seconds);

// stereo is 48 kHz. Blocks until the transcriber is done.
Transcription transcribe(const Transcriber & transcriber, const std::vector<float> & stereo, double bpm);

}  // namespace mrt
