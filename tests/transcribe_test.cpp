#include "transcribe.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace mrt;
    const auto is = [](const BeatNote & note, double beat, double beats, int pitch) {
        return std::abs(note.beat - beat) < 1e-9 && std::abs(note.beats - beats) < 1e-9 && note.pitch == pitch;
    };
    CHECK((chord_pitches("C:maj") == std::vector<int>{36, 48, 52, 55}));
    CHECK((chord_pitches("A:min7/b3") == std::vector<int>{36, 57, 60, 64, 67}));
    CHECK((chord_pitches("G:sus4(b7)") == std::vector<int>{43, 55, 60, 62, 65}));
    CHECK(chord_pitches("N").empty() && chord_pitches("").empty() && chord_pitches("H:maj").empty() && chord_pitches("C:odd").empty());

    // Four seconds at 120 BPM is eight beats, whatever tempo the transcriber heard.
    const auto heard = place_events(R"({"events": [
        {"time_seconds": 0.02, "chord": "C:maj", "notes": [{"pitch": 60, "track": 0, "end_time_seconds": 0.51}]},
        {"time_seconds": 0.49, "chord": "", "notes": [{"pitch": 62, "track": 1, "end_time_seconds": 0.5},
                                                      {"pitch": 62, "track": 0, "end_time_seconds": 1.0}]},
        {"time_seconds": 2.01, "chord": "N", "notes": []},
        {"time_seconds": 3.0, "chord": "G:min", "notes": [{"pitch": 64, "track": 0, "end_time_seconds": 9}, {"pitch": 200, "end_time_seconds": 4}]},
        {"time_seconds": 4.2, "chord": "D:min", "notes": [{"pitch": 65, "track": 0, "end_time_seconds": 5}]}]})", 120, 4);
    CHECK(heard.melody.size() == 3);
    CHECK(is(heard.melody[0], 0, 1, 60));
    CHECK(is(heard.melody[1], 1, 1, 62));  // Both lanes had it. It is one note, as long as the longer.
    CHECK(is(heard.melody[2], 6, 2, 64));  // Nothing outlasts the recording.
    CHECK(heard.chords.size() == 8);
    CHECK(is(heard.chords[0], 0, 4, 36) && is(heard.chords[4], 6, 2, 43));

    CHECK(place_events(R"({"events": []})", 120, 4).melody.empty());
    try {
        place_events("not json", 120, 4);
        CHECK(false);
    } catch (const std::runtime_error &) {}
    CHECK(!Transcriber{}.available());
    return 0;
}
